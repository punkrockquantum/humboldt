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
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import GatewayConfig, load_config
from .policy import BackendState, ClusterView, RouteRequest, make_policy, POLICIES
from .prefix import PrefixIndex, approx_tokens, chain_hashes, messages_to_text
from .stats import ArmStats, bootstrap_diff


class Router:
    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        self.backend_cfg = {b.name: b for b in cfg.backends}
        self.states = [BackendState(b.name, b.site, b.slots, b.prefill_tps, b.decode_tps,
                                    cfg.block_tokens, b.tier, b.cost_per_hour) for b in cfg.backends]
        self.index = PrefixIndex({b.name: int(b.cache_tokens * cfg.index_capacity_factor) // cfg.block_tokens
                                  for b in cfg.backends})
        self.view = ClusterView(self.states, cfg.rtt_ms, self.index)
        kw = {"ttft_slo_s": cfg.ttft_slo_s, "load_weight": cfg.load_weight}
        self.policies = {n: make_policy(n, **kw) for n in POLICIES}
        self.arms: dict[str, ArmStats] = {}
        self.decisions: deque = deque(maxlen=500)

    def arm_for(self, session_key: str, override: str | None) -> str:
        if override:
            if not self.cfg.allow_policy_override:
                raise HTTPException(403, "policy override disabled")
            if override not in self.policies:
                raise HTTPException(400, f"unknown policy {override}")
            return override
        ab = self.cfg.ab_test
        if ab.enabled:
            bucket = int(hashlib.sha1(session_key.encode()).hexdigest(), 16) % 100
            return self.cfg.policy if bucket < ab.treatment_pct else ab.control_policy
        return self.cfg.policy

    def stats(self, name: str) -> ArmStats:
        return self.arms.setdefault(name, ArmStats())

    def reset(self):
        self.index.clear()
        self.arms.clear()
        self.decisions.clear()
        for s in self.states:
            s.inflight = 0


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


async def _scrape_loop(router: Router, client: httpx.AsyncClient):
    while True:
        for st in router.states:
            url = router.backend_cfg[st.name].url.rstrip("/")
            try:
                r = await client.get(url + "/metrics", timeout=2.0)
                m = _parse_prometheus(r.text) if r.status_code == 200 else {}
                if "vllm:num_requests_waiting" in m:
                    st.reported_waiting = int(m["vllm:num_requests_waiting"])
                st.healthy = True
            except httpx.HTTPError:
                st.healthy = False
        await asyncio.sleep(router.cfg.scrape_interval_s)


def create_app(cfg: GatewayConfig) -> FastAPI:
    router = Router(cfg)

    @asynccontextmanager
    async def lifespan(app):
        limits = httpx.Limits(max_connections=1000, max_keepalive_connections=200)
        app.state.client = httpx.AsyncClient(timeout=cfg.request_timeout_s, limits=limits)
        task = asyncio.create_task(_scrape_loop(router, app.state.client)) if cfg.scrape_interval_s > 0 else None
        yield
        if task:
            task.cancel()
        await app.state.client.aclose()

    app = FastAPI(title="Humboldt", lifespan=lifespan)
    app.state.router = router

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "backends": {s.name: s.healthy for s in router.states}}

    @app.get("/v1/models")
    async def models(request: Request):
        for st in router.view.healthy():
            b = router.backend_cfg[st.name]
            try:
                r = await request.app.state.client.get(b.url.rstrip("/") + "/v1/models", headers=_auth(b))
                return JSONResponse(r.json(), status_code=r.status_code)
            except httpx.HTTPError:
                continue
        raise HTTPException(503, "no healthy backend")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        t_in = time.perf_counter()
        body = await request.json()
        messages = body.get("messages", [])
        text = messages_to_text(messages)
        hashes = chain_hashes(text, cfg.block_tokens)
        ptoks = approx_tokens(text)
        region = request.headers.get("x-client-region", cfg.default_region)
        skey = _session_key(request.headers, hashes, text)
        arm = router.arm_for(skey, request.headers.get("x-humboldt-policy"))
        policy = router.policies[arm]
        req = RouteRequest(region, ptoks, hashes, skey, body.get("max_tokens") or 256)
        stream = bool(body.get("stream"))
        client: httpx.AsyncClient = request.app.state.client

        tried: set = set()
        last_err = None
        for _attempt in range(cfg.max_retries + 1):
            if len(tried) >= len(router.states):
                break
            d = policy.choose(req, router.view, exclude=tried)
            tried.add(d.backend)
            st = router.view.by_name[d.backend]
            b = router.backend_cfg[d.backend]
            out_body = dict(body)
            if b.model:
                out_body["model"] = b.model
            if stream:
                out_body.setdefault("stream_options", {"include_usage": True})
            headers = {**_auth(b), "x-client-region": region, "content-type": "application/json"}
            st.inflight += 1
            router.index.record(d.backend, hashes)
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
                st.healthy = False
                last_err = e
                router.stats(arm).errors += 1
                continue

            router.decisions.append({"t": time.time(), "session": skey[:12], "region": region,
                                     "arm": arm, "backend": d.backend, "reason": d.reason,
                                     "est_ttft_s": d.est_ttft_s, "est_cached_tokens": d.est_cached_tokens,
                                     "scores": d.scores})
            resp_headers = {"x-humboldt-backend": d.backend, "x-humboldt-policy": arm}
            ctx = dict(t_in=t_in, st=st, arm=arm, hashes=hashes, text=text, ptoks=ptoks,
                       overhead_ms=overhead_ms, backend=d.backend)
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

    @app.get("/humboldt/stats")
    async def stats():
        arms = {k: v.summary() for k, v in router.arms.items()}
        out = {"arms": arms, "backends": [{"name": s.name, "site": s.site, "tier": s.tier,
                                           "healthy": s.healthy, "inflight": s.inflight,
                                           "reported_waiting": s.reported_waiting,
                                           "avg_service_s": round(s.avg_service_s, 3)}
                                          for s in router.states]}
        ab = cfg.ab_test
        if ab.enabled and cfg.policy in router.arms and ab.control_policy in router.arms:
            out["ab_ttft_p95_change"] = bootstrap_diff(list(router.arms[ab.control_policy].ttft),
                                                       list(router.arms[cfg.policy].ttft))
        return out

    @app.get("/humboldt/decisions")
    async def decisions(n: int = 50):
        return list(router.decisions)[-n:]

    @app.get("/humboldt/backends")
    async def backends():
        return [{"name": b.name, "url": b.url, "site": b.site, "tier": b.tier} for b in cfg.backends]

    @app.post("/humboldt/reset")
    async def reset():
        router.reset()
        return {"ok": True}

    return app


def _auth(b) -> dict:
    key = os.environ.get(b.api_key_env) if b.api_key_env else None
    return {"authorization": f"Bearer {key}"} if key else {}


def _finish(router: Router, ctx: dict, ttft: float, e2e: float, content: str, usage):
    st = ctx["st"]
    st.inflight = max(0, st.inflight - 1)
    st.observe_service(max(0.0, e2e) / router.cfg.time_scale)
    if content:
        reply_hashes = chain_hashes(ctx["text"] + f"<|assistant|>{content}", router.cfg.block_tokens)
        router.index.record(ctx["backend"], reply_hashes)
    cached = None
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
    router.stats(ctx["arm"]).add(ttft, e2e, ctx["overhead_ms"], ctx["ptoks"], cached)


async def _relay_stream(router: Router, resp: httpx.Response, ctx: dict):
    ttft = None
    content_parts: list[str] = []
    usage = None
    buf = b""
    try:
        async for chunk in resp.aiter_raw():
            if ttft is None:
                ttft = time.perf_counter() - ctx["t_in"]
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
