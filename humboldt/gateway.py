"""Humboldt gateway: an OpenAI-compatible router for inference backends.

    python -m humboldt.gateway --config config/example.yaml --port 8000

Clients point their OpenAI SDK base_url at the gateway. Optional headers:
  X-Session-Id       keeps a conversation's identity stable (else derived from the prefix)
  X-Client-Region    where the caller is (else the gateway's default region)
  X-Humboldt-Policy  force a policy for one request (only if allow_policy_override)

Nothing about prompt content is stored: only block hashes and token counts.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .auth import COOKIE, SESSION_TTL_S, AuthStore, auth_path, check_password_rules
from .config import ABConfig, BackendConfig, GatewayConfig, load_config, save_config, save_secrets
from . import catalog as cat
from fastapi import Depends
from fastapi.responses import FileResponse, RedirectResponse
from pathlib import Path
from dataclasses import asdict
from .policy import BackendState, ClusterView, RouteRequest, make_policy, POLICIES
from .prefix import PrefixIndex, approx_tokens, chain_hashes, messages_to_text
from .stats import ArmStats, bootstrap_diff
from .workflows import Workflows, key_of


class Router:
    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self.backend_cfg = {b.name: b for b in cfg.backends}
        self.states = [self._state_for(b) for b in cfg.backends]
        self.index = PrefixIndex({b.name: int(b.cache_tokens * cfg.index_capacity_factor) // cfg.block_tokens
                                  for b in cfg.backends})
        self.view = ClusterView(self.states, cfg.rtt_ms, self.index, self._build_tiers())
        self.apply_residency()
        kw = {"ttft_slo_s": cfg.ttft_slo_s, "load_weight": cfg.load_weight}
        self.policies = {n: make_policy(n, **kw) for n in POLICIES}
        self.arms: dict[str, ArmStats] = {}
        self.market: dict = {}
        from .rollout import Shadow
        self.shadow = Shadow()
        self.workflows = Workflows()
        self.decisions: deque = deque(maxlen=500)

    def arm_for(self, session_key: str, override: str | None) -> str:
        if override:
            if not self.cfg.allow_policy_override:
                raise HTTPException(403, "policy override disabled")
            if override not in self.policies:
                raise HTTPException(400, f"unknown policy {override}")
            return override
        if self.cfg.rollout:
            from .rollout import arm
            return arm(self.cfg, session_key)[0]
        ab = self.cfg.ab_test
        if ab.enabled:
            bucket = int(hashlib.sha1(session_key.encode()).hexdigest(), 16) % 100
            return self.cfg.policy if bucket < ab.treatment_pct else ab.control_policy
        return self.cfg.policy

    def _tiered(self) -> bool:
        return self.cfg.site_cache_tokens > 0 or any(b.cpu_cache_tokens or b.blend for b in self.cfg.backends)

    def _build_tiers(self):
        """Router-side view of engine KV tiers (CPU memory, site store), if any are configured."""
        if not self._tiered():
            return None
        from .kvtiers import TieredCache, TierSpec
        cfg = self.cfg
        specs = {b.name: TierSpec(b.cpu_cache_tokens, blend=b.blend, site_load_tps=cfg.site_load_tps) for b in cfg.backends}
        sites = {b.site for b in cfg.backends}
        return TieredCache({b.name: b.cache_tokens for b in cfg.backends}, specs, {b.name: b.site for b in cfg.backends},
                           {s: cfg.site_cache_tokens for s in sites}, cfg.block_tokens, cfg.index_capacity_factor)

    def apply_residency(self) -> None:
        self.view.allowed_sites = {r: set(s) for r, s in self.cfg.data_residency.items()} or None

    def record(self, name: str, hashes, chunks=()) -> None:
        self.index.record(name, hashes)
        if self.view.tiers is not None:
            self.view.tiers.store(name, hashes, chunks)

    # ---- live changes from the console -------------------------------------
    def _state_for(self, b) -> BackendState:
        st = BackendState(b.name, b.site, b.slots, b.prefill_tps, b.decode_tps,
                          self.cfg.block_tokens, b.tier, b.cost_per_hour)
        if b.gpu != "api":
            st.pending_prefill = 0.0      # tracked by the router: prompt tokens sent and not yet processed
        return st

    def upsert_backend(self, b) -> None:
        cap = int(b.cache_tokens * self.cfg.index_capacity_factor) // self.cfg.block_tokens
        old = self.view.by_name.get(b.name)
        st = self._state_for(b)
        if old:
            # update in place: requests in flight hold this object and settle their counts on it
            for f in ("site", "slots", "prefill_tps", "decode_tps", "block_tokens", "tier", "cost_per_hour"):
                setattr(old, f, getattr(st, f))
            old.pending_prefill = None if st.pending_prefill is None else float(sum(old.unread.values()))
            self.cfg.backends = [b if x.name == b.name else x for x in self.cfg.backends]
        else:
            self.states.append(st)
            self.cfg.backends.append(b)
        self.backend_cfg[b.name] = b
        if b.name not in self.index.caches or self.index.caches[b.name].capacity != cap:
            from .prefix import LRUBlockCache
            self.index.caches[b.name] = LRUBlockCache(cap)
        self.view.backends = self.states
        self.view.by_name = {s.name: s for s in self.states}
        self.view.tiers = self._build_tiers()   # tier settings may have changed; rebuild the estimate

    def remove_backend(self, name: str) -> None:
        self.states = [s for s in self.states if s.name != name]
        self.cfg.backends = [b for b in self.cfg.backends if b.name != name]
        self.backend_cfg.pop(name, None)
        self.index.caches.pop(name, None)
        self.view.backends = self.states
        self.view.by_name = {s.name: s for s in self.states}
        self.view.tiers = self._build_tiers()

    def rebuild_policies(self) -> None:
        kw = {"ttft_slo_s": self.cfg.ttft_slo_s, "load_weight": self.cfg.load_weight}
        self.policies = {n: make_policy(n, **kw) for n in POLICIES}

    def stats(self, name: str) -> ArmStats:
        return self.arms.setdefault(name, ArmStats())

    def reset(self):
        self.index.clear()
        if self.view.tiers is not None:
            self.view.tiers.clear()
        self.arms.clear()
        self.workflows.reset()
        self.decisions.clear()
        for s in self.states:
            s.inflight = 0
            s.unread.clear()
            if s.pending_prefill is not None:
                s.pending_prefill = 0.0


def _session_key(headers, hashes, text) -> str:
    sk = headers.get("x-session-id")
    if sk:
        return sk
    # Same system prompt + first user turn => same conversation.
    return hashes[min(len(hashes), 4) - 1] if hashes else hashlib.sha1(text[:2048].encode()).hexdigest()


def _parse_prometheus(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        try:
            name, value = line.rsplit(" ", 1)
            out[name.split("{")[0]] = float(value)
        except ValueError:
            continue
    return out


async def _feeds_loop(router: Router, client: httpx.AsyncClient):
    from . import feeds
    while True:
        fc = router.cfg.feeds or {}
        if fc.get("enabled"):
            def key(cid):
                return (router.cfg.credentials.get(cid) or {}).get("key") if cid else None
            router.market = await feeds.fetch_all(client, fc.get("openrouter_models") or [], key(fc.get("openrouter_credential")),
                                                  key(fc.get("shadeform_credential")), bool(fc.get("carbon", True)))
            for st in router.states:
                b = router.backend_cfg.get(st.name)
                if b is not None and b.gpu == "api":
                    label = cat.PROVIDERS.get(b.provider, {}).get("label", b.provider).split()[0]
                    st.external_ttft_s = feeds.provider_ttft_s(router.market, label, b.model)
        await asyncio.sleep(max(60, float(fc.get("refresh_s", 300))))


async def _scrape_loop(router: Router, client: httpx.AsyncClient):
    while True:
        for st in list(router.states):
            bc = router.backend_cfg.get(st.name)
            if bc is None:
                continue
            url = bc.url.rstrip("/")
            try:
                r = await client.get(url + "/metrics", timeout=2.0)
                m = _parse_prometheus(r.text) if r.status_code == 200 else {}
                if "vllm:num_requests_waiting" in m:
                    st.reported_waiting = int(m["vllm:num_requests_waiting"])
                for k in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):   # name varies by vLLM version
                    if k in m:
                        st.kv_usage = float(m[k])
                        break
                st.healthy = True
            except httpx.HTTPError:
                st.healthy = False
        await asyncio.sleep(router.cfg.scrape_interval_s)


def create_app(cfg: GatewayConfig, auth: AuthStore | None = None) -> FastAPI:
    router = Router(cfg)
    auth = auth or AuthStore(auth_path(cfg.config_path))

    @asynccontextmanager
    async def lifespan(app):
        limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
        app.state.client = httpx.AsyncClient(timeout=cfg.request_timeout_s, limits=limits)
        task = asyncio.create_task(_scrape_loop(router, app.state.client)) if cfg.scrape_interval_s > 0 else None
        feeds_task = asyncio.create_task(_feeds_loop(router, app.state.client))
        if auth.setup_code:
            print(f"\n  Humboldt console: open /ui and create the admin account with setup code {auth.setup_code}\n", flush=True)
        yield
        if task:
            task.cancel()
        feeds_task.cancel()
        await app.state.client.aclose()

    app = FastAPI(title="Humboldt", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router = router
    app.state.auth = auth

    def require_admin(request: Request) -> str:
        """Console session cookie, or the automation token header if one is configured."""
        if cfg.admin_token_env:
            want = os.environ.get(cfg.admin_token_env)
            got = request.headers.get("x-humboldt-admin")
            if want and got and hmac.compare_digest(want, got):
                return "token"
        user = auth.check_session(request.cookies.get(COOKIE))
        if not user:
            raise HTTPException(401, "Sign in to continue." if auth.configured else "Create the admin account first.")
        if request.method not in ("GET", "HEAD") and request.headers.get("x-humboldt-console") != "1":
            raise HTTPException(403, "Console requests must come from the console.")   # CSRF guard
        return user

    app.state.require_admin = require_admin
    guard = [Depends(require_admin)]

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "backends": {s.name: s.healthy for s in router.states}}

    def require_inference_key(request: Request) -> None:
        """Optional client authentication for /v1. Fails closed if the variable is named but empty."""
        if not cfg.inference_keys_env:
            return
        keys = [k.strip() for k in os.environ.get(cfg.inference_keys_env, "").split(",") if k.strip()]
        if not keys:
            raise HTTPException(503, f"No client keys are set in {cfg.inference_keys_env}.")
        scheme, _, got = request.headers.get("authorization", "").partition(" ")
        got = got.strip().encode() if scheme.lower() == "bearer" else b""
        if not any([hmac.compare_digest(k.encode(), got) for k in keys]):
            raise HTTPException(401, "Missing or unknown API key.", headers={"www-authenticate": "Bearer"})

    client_guard = [Depends(require_inference_key)]

    @app.post("/v1/workflows/complete", dependencies=client_guard)
    async def complete_workflow(request: Request):
        """The client says a workflow has ended, and optionally whether it succeeded."""
        wid = request.headers.get("x-workflow-id")
        if not wid:
            raise HTTPException(400, "Send the X-Workflow-Id header.")
        raw = await request.body()
        try:
            success = json.loads(raw).get("success") if raw else None
        except (ValueError, AttributeError):
            raise HTTPException(400, 'The body must be JSON such as {"success": true}.')
        if success not in (True, False, None):
            raise HTTPException(400, "success must be true or false.")
        done = router.workflows.complete(key_of(wid), success, time.perf_counter(), router.arms, cfg.time_scale)
        if done is None:
            raise HTTPException(404, "No open workflow with this ID.")
        return done

    @app.get("/v1/models", dependencies=client_guard)
    async def models(request: Request):
        for st in router.view.healthy():
            b = router.backend_cfg[st.name]
            try:
                r = await request.app.state.client.get(b.url.rstrip("/") + "/v1/models", headers=_auth(b, cfg))
                return JSONResponse(r.json(), status_code=r.status_code)
            except httpx.HTTPError:
                continue
        raise HTTPException(503, "no healthy backend")

    @app.post("/v1/chat/completions", dependencies=client_guard)
    async def chat(request: Request):
        t_in = time.perf_counter()
        body = await request.json()
        messages = body.get("messages", [])
        text = messages_to_text(messages)
        hashes = chain_hashes(text, cfg.block_tokens)
        # position-independent keys per message, for engines that reuse chunks anywhere
        chunks = [h for m in messages for h in chain_hashes(messages_to_text([m]), cfg.block_tokens)] \
            if router.view.tiers is not None else ()
        ptoks = approx_tokens(text)
        region = request.headers.get("x-client-region", cfg.default_region)
        skey = _session_key(request.headers, hashes, text)
        wid = request.headers.get("x-workflow-id")
        group = key_of(wid) if wid else skey      # what stays on one side of a split, and one unit in the statistics
        arm = router.arm_for(group, request.headers.get("x-humboldt-policy"))
        if wid:
            router.workflows.start_call(group, arm, t_in)
        policy = router.policies[arm]
        req = RouteRequest(region, ptoks, hashes, skey, body.get("max_tokens") or 256, chunks)
        shadow_on = bool(cfg.rollout) and cfg.rollout.get("mode") == "shadow" and not request.headers.get("x-humboldt-policy")
        stream = bool(body.get("stream"))
        client: httpx.AsyncClient = request.app.state.client

        tried: set = set()
        last_err = None
        for _attempt in range(cfg.max_retries + 1):
            if len(tried) >= len(router.states):
                break
            try:
                d = policy.choose(req, router.view, exclude=tried)
            except (ValueError, ZeroDivisionError):   # no backend left that this caller may use
                last_err = last_err or "no healthy backend in the sites this caller's data may go to"
                break
            if shadow_on and not tried:
                _record_shadow(router, req, d.backend)
            tried.add(d.backend)
            st = router.view.by_name[d.backend]
            b = router.backend_cfg[d.backend]
            out_body = dict(body)
            if b.model:
                out_body["model"] = b.model
            if stream:
                out_body.setdefault("stream_options", {"include_usage": True})
            headers = {**_auth(b, cfg), "x-client-region": region, "content-type": "application/json"}
            st.inflight += 1
            ticket = st.sent(max(1, ptoks - router.view.index.match(d.backend, hashes) * cfg.block_tokens))
            router.record(d.backend, hashes, chunks)
            overhead_ms = (time.perf_counter() - t_in) * 1000
            try:
                upstream = client.build_request("POST", b.url.rstrip("/") + "/v1/chat/completions",
                                                json=out_body, headers=headers)
                resp = await client.send(upstream, stream=True)
                if resp.status_code >= 500:
                    await resp.aclose()
                    raise httpx.HTTPStatusError("upstream 5xx", request=upstream, response=resp)
            except httpx.HTTPError as e:
                st.inflight -= 1
                st.first_token(ticket)
                st.healthy = False
                last_err = e
                router.stats(arm).errors += 1
                continue

            router.decisions.append({"t": time.time(), "session": skey[:12], "region": region,
                                     "arm": arm, "backend": d.backend, "reason": d.reason,
                                     "est_ttft_s": d.est_ttft_s, "est_cached_tokens": d.est_cached_tokens,
                                     "scores": d.scores})
            resp_headers = {"x-humboldt-backend": d.backend, "x-humboldt-policy": arm}
            ctx = dict(t_in=t_in, st=st, arm=arm, skey=group, hashes=hashes, text=text, ptoks=ptoks,
                       overhead_ms=overhead_ms, backend=d.backend, ticket=ticket)
            if stream:
                return StreamingResponse(_relay_stream(router, resp, ctx), status_code=resp.status_code,
                                         media_type="text/event-stream", headers=resp_headers)
            raw = await resp.aread()
            await resp.aclose()
            data = json.loads(raw) if raw else {}
            now = time.perf_counter()
            content = ""
            try:
                content = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                pass
            _finish(router, ctx, ttft=now - t_in, e2e=now - t_in, content=content, usage=data.get("usage"))
            return JSONResponse(data, status_code=resp.status_code, headers=resp_headers)

        raise HTTPException(502, f"all backends failed: {last_err}")

    @app.get("/humboldt/stats", dependencies=guard)
    async def stats():
        arms = {k: v.summary() for k, v in router.arms.items()}
        out = {"arms": arms, "backends": [{"name": s.name, "site": s.site, "tier": s.tier,
                                           "healthy": s.healthy, "inflight": s.inflight, "unread_prompt_tokens": s.pending_prefill,
                                           "reported_waiting": s.reported_waiting,
                                           "avg_service_s": round(s.avg_service_s, 3)}
                                          for s in router.states]}
        out["workflows"] = router.workflows.summary(router.arms, sum(b.cost_per_hour for b in cfg.backends), cfg.time_scale)
        ab = cfg.ab_test
        if ab.enabled and cfg.policy in router.arms and ab.control_policy in router.arms:
            out["ab_ttft_p95_change"] = bootstrap_diff(list(router.arms[ab.control_policy].ttft),
                                                       list(router.arms[cfg.policy].ttft))
        return out

    @app.get("/humboldt/decisions", dependencies=guard)
    async def decisions(n: int = 50):
        return list(router.decisions)[-n:]

    @app.get("/humboldt/backends", dependencies=guard)
    async def backends():
        return [{"name": b.name, "url": b.url, "site": b.site, "tier": b.tier} for b in cfg.backends]

    @app.post("/humboldt/reset", dependencies=guard)
    async def reset():
        router.reset()
        return {"ok": True}

    _mount_console(app, router)
    return app


# --------------------------------------------------------------------- console

UI_FILE = Path(__file__).parent / "ui" / "index.html"
NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789-_")
CONNECTOR_FIELDS = ("url", "site", "tier", "provider", "gpu", "gpu_count", "model", "slots", "prefill_tps",
                    "decode_tps", "cache_tokens", "cost_per_hour", "credential", "cpu_cache_tokens", "blend")


def _mount_console(app: FastAPI, router: Router):
    cfg, auth = router.cfg, app.state.auth
    guard = [Depends(app.state.require_admin)]

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def set_cookie(resp, request: Request, token: str):
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure, path="/", max_age=SESSION_TTL_S)

    def consoleonly(request: Request):
        if request.headers.get("x-humboldt-console") != "1":
            raise HTTPException(403, "Console requests must come from the console.")

    # ---- pages
    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/ui")

    @app.get("/ui", include_in_schema=False)
    async def ui():
        return FileResponse(UI_FILE, media_type="text/html", headers={
            "cache-control": "no-store", "x-frame-options": "DENY", "referrer-policy": "no-referrer",
            "content-security-policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                       "style-src 'self' 'unsafe-inline'; font-src data:; img-src 'self' data:; "
                                       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})

    # ---- sign-in
    @app.get("/humboldt/auth/status")
    async def auth_status(request: Request):
        user = auth.check_session(request.cookies.get(COOKIE))
        return {"configured": auth.configured, "signed_in": bool(user), "username": user}

    @app.post("/humboldt/auth/setup", dependencies=[Depends(consoleonly)])
    async def auth_setup(request: Request):
        if auth.configured:
            raise HTTPException(409, "The admin account already exists. Sign in instead.")
        ip = client_ip(request)
        if auth.wait_s(ip):
            raise HTTPException(429, f"Too many attempts. Try again in {int(auth.wait_s(ip)) + 1} seconds.")
        body = await request.json()
        if not hmac.compare_digest(str(body.get("setup_code", "")).strip(), auth.setup_code or "!"):
            auth.record_failure(ip)
            raise HTTPException(403, "That setup code is wrong. It is printed in the gateway log when it starts.")
        username, password = str(body.get("username", "")).strip(), str(body.get("password", ""))
        err = check_password_rules(username, password)
        if err:
            raise HTTPException(400, err)
        auth.set_user(username, password)
        resp = JSONResponse({"ok": True, "username": username})
        set_cookie(resp, request, auth.new_session())
        return resp

    @app.post("/humboldt/auth/login", dependencies=[Depends(consoleonly)])
    async def auth_login(request: Request):
        ip = client_ip(request)
        if auth.wait_s(ip):
            raise HTTPException(429, f"Too many attempts. Try again in {int(auth.wait_s(ip)) + 1} seconds.")
        body = await request.json()
        ok = await asyncio.to_thread(auth.verify, str(body.get("username", "")).strip(), str(body.get("password", "")))
        if not ok:
            auth.record_failure(ip)
            raise HTTPException(401, "That username and password don't match.")
        auth.clear_failures(ip)
        resp = JSONResponse({"ok": True, "username": auth.user["username"]})
        set_cookie(resp, request, auth.new_session())
        return resp

    @app.post("/humboldt/auth/logout", dependencies=[Depends(consoleonly)])
    async def auth_logout(request: Request):
        auth.end_session(request.cookies.get(COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE, path="/")
        return resp

    @app.post("/humboldt/auth/password", dependencies=guard)
    async def auth_password(request: Request):
        body = await request.json()
        ok = await asyncio.to_thread(auth.verify, auth.user["username"], str(body.get("current", "")))
        if not ok:
            raise HTTPException(401, "Your current password is wrong.")
        new = str(body.get("new", ""))
        err = check_password_rules(auth.user["username"], new)
        if err:
            raise HTTPException(400, err)
        auth.set_user(auth.user["username"], new)
        auth.end_all_sessions()
        resp = JSONResponse({"ok": True})
        set_cookie(resp, request, auth.new_session())
        return resp

    # ---- catalogue
    @app.get("/humboldt/catalog", dependencies=guard)
    async def get_catalog():
        return cat.catalog()

    @app.get("/humboldt/estimate", dependencies=guard)
    async def get_estimate(gpu: str, model: str, gpu_count: int | None = None):
        return cat.estimate(gpu, model, gpu_count)

    # ---- API keys (Settings)
    def credential_view(cid: str, c: dict) -> dict:
        key = c.get("key", "")
        return {"id": cid, "name": c.get("name", cid), "provider": c.get("provider", "custom"),
                "ending": key[-4:] if len(key) >= 8 else "", "added": c.get("added"),
                "used_by": [b.name for b in cfg.backends if b.credential == cid]}

    @app.get("/humboldt/credentials", dependencies=guard)
    async def list_credentials():
        return [credential_view(k, v) for k, v in cfg.credentials.items()]

    @app.post("/humboldt/credentials", dependencies=guard)
    async def add_credential(request: Request):
        body = await request.json()
        name, key = str(body.get("name", "")).strip(), str(body.get("key", "")).strip()
        if not name or len(name) > 60:
            raise HTTPException(400, "Give the key a name, such as Together production.")
        if len(key) < 8:
            raise HTTPException(400, "Paste the full API key.")
        base = "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")[:40] or "key"
        cid, i = base, 2
        while cid in cfg.credentials:
            cid, i = f"{base}-{i}", i + 1
        cfg.credentials[cid] = {"name": name, "provider": str(body.get("provider") or "custom"),
                                "key": key, "added": int(time.time())}
        save_secrets(cfg)
        return credential_view(cid, cfg.credentials[cid])

    @app.put("/humboldt/credentials/{cid}", dependencies=guard)
    async def replace_credential(cid: str, request: Request):
        if cid not in cfg.credentials:
            raise HTTPException(404, "No saved key with that id.")
        body = await request.json()
        if body.get("name"):
            cfg.credentials[cid]["name"] = str(body["name"]).strip()[:60]
        if body.get("key"):
            if len(str(body["key"]).strip()) < 8:
                raise HTTPException(400, "Paste the full API key.")
            cfg.credentials[cid]["key"] = str(body["key"]).strip()
            cfg.credentials[cid]["added"] = int(time.time())
        save_secrets(cfg)
        return credential_view(cid, cfg.credentials[cid])

    @app.delete("/humboldt/credentials/{cid}", dependencies=guard)
    async def delete_credential(cid: str):
        if cid not in cfg.credentials:
            raise HTTPException(404, "No saved key with that id.")
        users = [b.name for b in cfg.backends if b.credential == cid]
        if users:
            raise HTTPException(409, f"In use by {', '.join(users)}. Choose another key for them first.")
        del cfg.credentials[cid]
        save_secrets(cfg)
        return {"ok": True}

    # ---- connectors
    def connector_view(b: BackendConfig) -> dict:
        st = router.view.by_name.get(b.name)
        d = {k: getattr(b, k) for k in ("name",) + CONNECTOR_FIELDS}
        d["has_key"] = bool(_auth(b, cfg))
        if st:
            d.update(healthy=st.healthy, inflight=st.inflight, reported_waiting=st.reported_waiting)
        return d

    @app.get("/humboldt/connectors", dependencies=guard)
    async def list_connectors():
        return [connector_view(b) for b in cfg.backends]

    @app.post("/humboldt/connectors/test", dependencies=guard)
    async def test_connector(request: Request):
        body = await request.json()
        url = (body.get("url") or "").rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise HTTPException(400, "Enter an address starting with http:// or https://")
        key = None
        if body.get("credential"):
            key = (cfg.credentials.get(body["credential"]) or {}).get("key")
        elif body.get("name") in router.backend_cfg:
            key = (_auth(router.backend_cfg[body["name"]], cfg).get("authorization") or "")[7:] or None
        headers = {"authorization": f"Bearer {key}"} if key else {}
        t0 = time.perf_counter()
        try:
            r = await request.app.state.client.get(url + "/v1/models", headers=headers, timeout=10)
        except httpx.HTTPError as e:
            return {"ok": False, "error": f"Could not reach {url} ({type(e).__name__}). Check the address and that the server is running."}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if r.status_code in (401, 403):
            return {"ok": False, "latency_ms": ms,
                    "error": "The endpoint refused the request. Choose the right API key." if key else
                             "This endpoint needs an API key. Add one in Settings, then choose it here."}
        if r.status_code >= 400:
            return {"ok": False, "latency_ms": ms, "error": f"The endpoint answered {r.status_code} to /v1/models. Check the address ends before /v1."}
        try:
            models = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
        except ValueError:
            models = []
        return {"ok": True, "latency_ms": ms, "models": models[:500]}

    @app.put("/humboldt/connectors/{name}", dependencies=guard)
    async def put_connector(name: str, request: Request):
        body = await request.json()
        if not name or set(name) - NAME_OK:
            raise HTTPException(400, "Names use lower-case letters, digits, - and _ only.")
        if not str(body.get("url", "")).startswith(("http://", "https://")):
            raise HTTPException(400, "Enter an address starting with http:// or https://")
        if body.get("credential") and body["credential"] not in cfg.credentials:
            raise HTTPException(400, "That API key no longer exists. Choose another in the list.")
        existing = router.backend_cfg.get(name)
        fields = {k: body[k] for k in CONNECTOR_FIELDS if k in body}
        if "credential" in body and not body["credential"]:
            fields["credential"] = None
        base = {k: v for k, v in asdict(existing).items() if k != "name"} if existing else {}
        b = BackendConfig(name=name, **{**base, **fields})
        known = {s for _, s in cfg.rtt_ms}
        if b.site not in known:
            for r in {r for r, _ in cfg.rtt_ms} or {cfg.default_region}:
                cfg.rtt_ms.setdefault((r, b.site), 2.0 if r == b.site else 50.0)
        router.upsert_backend(b)
        save_config(cfg)
        return connector_view(b)

    @app.delete("/humboldt/connectors/{name}", dependencies=guard)
    async def delete_connector(name: str):
        if name not in router.backend_cfg:
            raise HTTPException(404, f"No connector called {name}")
        router.remove_backend(name)
        save_config(cfg)
        return {"ok": True}

    # ---- rollout, pilot, trust
    from . import rollout as RO

    def rollout_view():
        r = RO.settings(cfg)
        return {**r, "policy": cfg.policy, "shadow": router.shadow.summary(),
                "arms": {k: v.summary() for k, v in router.arms.items()}}

    @app.get("/humboldt/rollout", dependencies=guard)
    async def get_rollout():
        return rollout_view()

    @app.put("/humboldt/rollout", dependencies=guard)
    async def put_rollout(request: Request):
        body = await request.json()
        r = {**RO.settings(cfg)}
        if "mode" in body:
            if body["mode"] not in ("shadow", "canary", "split", "full", "stopped"):
                raise HTTPException(400, "Mode must be shadow, canary, split, full or stopped.")
            r["mode"] = body["mode"]
            r.pop("stopped", None)
        for k in ("canary_pct", "split_pct"):
            if k in body:
                r[k] = min(100, max(1, int(body[k])))
        if "control_policy" in body:
            if body["control_policy"] not in POLICIES or body["control_policy"] == cfg.policy:
                raise HTTPException(400, "Choose a different policy for the current setup.")
            r["control_policy"] = body["control_policy"]
        if "guardrail" in body:
            g = body["guardrail"]
            r["guardrail"] = {"max_p95_regression_pct": max(1, float(g.get("max_p95_regression_pct", 20))),
                              "max_error_rate_pct": max(0.1, float(g.get("max_error_rate_pct", 2))),
                              "min_requests": max(50, int(g.get("min_requests", 200)))}
        cfg.rollout = r
        save_config(cfg)
        return rollout_view()

    @app.post("/humboldt/rollout/stop", dependencies=guard)
    async def stop_rollout():
        RO.trip(cfg, "Stopped by hand from the console")
        save_config(cfg)
        return rollout_view()

    @app.get("/humboldt/pilot", dependencies=guard)
    async def get_pilot():
        return {"plan": cfg.pilot or {}, "verdict": RO.pilot_verdict(cfg, router.arms), "rollout": RO.settings(cfg)}

    @app.put("/humboldt/pilot", dependencies=guard)
    async def put_pilot(request: Request):
        b = await request.json()
        if b.get("metric") not in RO.METRICS:
            raise HTTPException(400, "Metric must be one of: " + ", ".join(RO.METRICS) + ".")
        cfg.pilot = {"customer": str(b.get("customer", ""))[:120], "metric": b["metric"],
                     "target_improvement_pct": max(1.0, min(90.0, float(b.get("target_improvement_pct", 20)))),
                     "min_requests": max(500, int(b.get("min_requests", 5000))),
                     "start": str(b.get("start", ""))[:20], "end": str(b.get("end", ""))[:20],
                     "pilot_fee": str(b.get("pilot_fee", ""))[:60], "conversion": str(b.get("conversion", ""))[:400],
                     "agreed_at": time.time()}
        save_config(cfg)
        return {"plan": cfg.pilot, "verdict": RO.pilot_verdict(cfg, router.arms)}

    @app.get("/humboldt/pilot/report", dependencies=guard, include_in_schema=False)
    async def pilot_report():
        from .pilot_report import render
        from fastapi.responses import HTMLResponse
        return HTMLResponse(render(cfg, router, RO.pilot_verdict(cfg, router.arms)),
                            headers={"content-security-policy": "default-src 'none'; style-src 'unsafe-inline'"})

    @app.get("/humboldt/trust", dependencies=guard)
    async def trust():
        from .auth import auth_path
        from .config import _secrets_path
        sp = _secrets_path(cfg.config_path) if cfg.config_path else None
        ap = auth_path(cfg.config_path)
        mode = lambda p: format(os.stat(p).st_mode & 0o777, "04o") if p and p.exists() else None
        fc = cfg.feeds or {}
        outbound = ["the inference servers you configured (requests are forwarded there)"]
        if fc.get("enabled"):
            outbound += ["openrouter.ai (public model statistics)" for _ in [0] if fc.get("openrouter_models")]
            outbound += ["api.shadeform.ai (public GPU prices)"]
            if fc.get("carbon", True):
                outbound.append("api.carbonintensity.org.uk (public grid data)")
        return {
            "prompt_content_stored": False,
            "stored": {"prefix_hashes": sum(len(c) for c in router.index.caches.values()),
                       "decision_log_entries": len(router.decisions),
                       "timing_samples": sum(len(a.ttft) for a in router.arms.values())},
            "retention": "In memory only. Restarting the gateway clears hashes, decisions and timings.",
            "outbound_connections": outbound,
            "data_residency": {r: sorted(s) for r, s in cfg.data_residency.items()} or "no limits set",
            "api_keys": {"count": len(cfg.credentials), "file_mode": mode(sp), "in_config_file": False},
            "admin_account": {"configured": auth.configured, "password_hash": "PBKDF2-SHA256, 600,000 iterations",
                              "file_mode": mode(ap)},
            "sessions": "HttpOnly, SameSite=Strict cookies; 12-hour idle expiry",
            "inference_endpoint_auth": (f"client API key required (keys read from {cfg.inference_keys_env})" if cfg.inference_keys_env
                                        else "off: set inference_keys_env, or keep /v1 on a private network"),
        }

    # ---- live market data
    @app.get("/humboldt/market", dependencies=guard)
    async def get_market():
        from .feeds import cheapest_by_gpu
        m = router.market or {}
        return {"settings": {k: v for k, v in (cfg.feeds or {}).items()},
                "fetched_at": m.get("fetched_at"), "errors": m.get("errors", {}),
                "providers": m.get("openrouter", []), "gpus_cheapest": cheapest_by_gpu(m.get("gpus", [])),
                "gpu_offers": len(m.get("gpus", [])), "carbon_uk": m.get("carbon_uk", [])}

    @app.put("/humboldt/feeds", dependencies=guard)
    async def put_feeds(request: Request):
        body = await request.json()
        models = [str(x).strip() for x in body.get("openrouter_models", []) if str(x).strip()]
        for cid in (body.get("openrouter_credential"), body.get("shadeform_credential")):
            if cid and cid not in cfg.credentials:
                raise HTTPException(400, "That API key no longer exists. Choose another in the list.")
        cfg.feeds = {"enabled": bool(body.get("enabled")), "openrouter_models": models[:20],
                     "openrouter_credential": body.get("openrouter_credential") or None,
                     "shadeform_credential": body.get("shadeform_credential") or None,
                     "carbon": bool(body.get("carbon", True)), "refresh_s": max(60, int(body.get("refresh_s", 300)))}
        save_config(cfg)
        if cfg.feeds["enabled"]:
            from . import feeds as F
            key = lambda cid: (cfg.credentials.get(cid) or {}).get("key") if cid else None
            router.market = await F.fetch_all(request.app.state.client, models, key(cfg.feeds["openrouter_credential"]),
                                              key(cfg.feeds["shadeform_credential"]), cfg.feeds["carbon"])
        return await get_market()

    # ---- routing
    def routing_view() -> dict:
        regions = sorted({r for r, _ in cfg.rtt_ms} | {cfg.default_region})
        return {"policy": cfg.policy, "ttft_slo_s": cfg.ttft_slo_s,
                "load_weight": cfg.load_weight if cfg.load_weight is not None else 0.25,
                "default_region": cfg.default_region, "spillover": any(b.tier == "partner" for b in cfg.backends),
                "ab_test": {"enabled": cfg.ab_test.enabled, "treatment_pct": cfg.ab_test.treatment_pct,
                            "control_policy": cfg.ab_test.control_policy},
                "regions": regions, "rtt_ms": [{"region": r, "site": s, "ms": v} for (r, s), v in cfg.rtt_ms.items()],
                "site_cache_tokens": cfg.site_cache_tokens,
                "data_residency": {r: sorted(s) for r, s in cfg.data_residency.items()}}

    @app.get("/humboldt/routing", dependencies=guard)
    async def get_routing():
        return routing_view()

    @app.put("/humboldt/routing", dependencies=guard)
    async def put_routing(request: Request):
        body = await request.json()
        if "policy" in body:
            if body["policy"] not in POLICIES:
                raise HTTPException(400, f"Unknown policy {body['policy']}")
            cfg.policy = body["policy"]
        if "ttft_slo_s" in body:
            cfg.ttft_slo_s = max(0.1, float(body["ttft_slo_s"]))
        if "load_weight" in body:
            cfg.load_weight = max(0.0, float(body["load_weight"]))
        if "default_region" in body:
            cfg.default_region = str(body["default_region"])
        if "ab_test" in body:
            ab = body["ab_test"]
            if ab.get("control_policy", cfg.ab_test.control_policy) not in POLICIES:
                raise HTTPException(400, "Unknown control policy")
            cfg.ab_test = ABConfig(bool(ab.get("enabled", cfg.ab_test.enabled)),
                                   min(100, max(0, int(ab.get("treatment_pct", cfg.ab_test.treatment_pct)))),
                                   ab.get("control_policy", cfg.ab_test.control_policy))
        if "rtt_ms" in body:
            for row in body["rtt_ms"]:
                cfg.rtt_ms[(row["region"], row["site"])] = float(row["ms"])
        if "data_residency" in body:
            dr = body["data_residency"] or {}
            sites = {b.site for b in cfg.backends}
            for region, allowed in dr.items():
                if not allowed:
                    raise HTTPException(400, f"Callers in {region} need at least one site they may use.")
                unknown = set(allowed) - sites
                if unknown:
                    raise HTTPException(400, f"Unknown site: {', '.join(sorted(unknown))}")
            cfg.data_residency = {r: sorted(a) for r, a in dr.items()}
            router.apply_residency()
        if "site_cache_tokens" in body:
            cfg.site_cache_tokens = max(0, int(body["site_cache_tokens"]))
            router.view.tiers = router._build_tiers()
        router.rebuild_policies()
        save_config(cfg)
        return routing_view()


def _record_shadow(router: Router, req: RouteRequest, control_backend: str) -> None:
    """Shadow mode: what Humboldt would have chosen, priced on the same estimator. Touches no traffic."""
    try:
        h = router.policies[router.cfg.policy]
        hd = h.choose(req, router.view)
        cs, ce = router.view.by_name[control_backend], router.view.by_name[hd.backend]
        est_c = h.estimate(req, cs, router.view)[0]
        est_h = h.estimate(req, ce, router.view)[0]
        near = min(router.view.rtt_s(req.client_region, b.site) for b in router.view.backends)
        router.shadow.add(control_backend, hd.backend, est_c, est_h,
                          router.view.rtt_s(req.client_region, ce.site) > near + 1e-9)
    except (ValueError, ZeroDivisionError, KeyError, AttributeError):
        pass


def _auth(b, cfg) -> dict:
    cred = cfg.credentials.get(b.credential) if b.credential else None
    key = (cred or {}).get("key") or b.api_key or (os.environ.get(b.api_key_env) if b.api_key_env else None)
    return {"authorization": f"Bearer {key}"} if key else {}


def _finish(router: Router, ctx: dict, ttft: float, e2e: float, content: str, usage):
    st = ctx["st"]
    st.first_token(ctx["ticket"])
    ttft, e2e = ttft / router.cfg.time_scale, e2e / router.cfg.time_scale   # demos run faster than real time
    st.inflight = max(0, st.inflight - 1)
    st.observe_service(max(0.0, e2e))
    if content:
        reply_hashes = chain_hashes(ctx["text"] + f"<|assistant|>{content}", router.cfg.block_tokens)
        router.record(ctx["backend"], reply_hashes)
    cached = None
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
    router.stats(ctx["arm"]).add(ttft, e2e, ctx["overhead_ms"], ctx["ptoks"], cached, ctx.get("skey"))
    if router.cfg.rollout:
        from .rollout import check_guardrail, trip
        # the check resamples conversations, so run it every 25 requests rather than on each one
        n = sum(a.requests for a in router.arms.values())
        reason = check_guardrail(router.cfg, router.arms) if n % 25 == 0 else None
        if reason:
            trip(router.cfg, reason)
            save_config(router.cfg)


async def _relay_stream(router: Router, resp: httpx.Response, ctx: dict):
    ttft = None
    content_parts: list[str] = []
    usage = None
    buf = b""
    try:
        async for chunk in resp.aiter_raw():
            if ttft is None:
                ttft = time.perf_counter() - ctx["t_in"]
                ctx["st"].first_token(ctx["ticket"])
            yield chunk
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    ev = json.loads(payload)
                except ValueError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        content_parts.append(piece)
    finally:
        await resp.aclose()
        e2e = time.perf_counter() - ctx["t_in"]
        _finish(router, ctx, ttft if ttft is not None else e2e, e2e, "".join(content_parts), usage)


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/example.yaml")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--time-scale", type=float, default=None, help="demos only; match the mocks")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.time_scale:
        cfg.time_scale = a.time_scale
    uvicorn.run(create_app(cfg), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
