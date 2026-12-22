"""API keys and connectors: which servers the router may use."""
from __future__ import annotations

import time
from dataclasses import asdict

import httpx
from fastapi import FastAPI, HTTPException, Request

from .. import catalog as cat
from ..config import BackendConfig, save_config, save_secrets
from .router import Router, auth_headers
from .web import body_of, guard, number

NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789-_")
CONNECTOR_FIELDS = ("url", "site", "tier", "provider", "gpu", "gpu_count", "model", "slots", "prefill_tps",
                    "decode_tps", "cache_tokens", "cost_per_hour", "credential", "cpu_cache_tokens", "blend")
NUMBERS = {"gpu_count": (1, True), "slots": (1, True), "prefill_tps": (1, False), "decode_tps": (1, False),   # lowest, whole
           "cache_tokens": (0, True), "cost_per_hour": (0, False), "cpu_cache_tokens": (0, True)}


def register(app: FastAPI, router: Router) -> None:
    cfg = router.cfg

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
        body = await body_of(request)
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
        body = await body_of(request)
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
        d["has_key"] = bool(auth_headers(b, cfg))
        if st:
            d.update(healthy=st.healthy, inflight=st.inflight, reported_waiting=st.reported_waiting)
        return d

    @app.get("/humboldt/connectors", dependencies=guard)
    async def list_connectors():
        return [connector_view(b) for b in cfg.backends]

    @app.post("/humboldt/connectors/test", dependencies=guard)
    async def test_connector(request: Request):
        body = await body_of(request)
        url = (body.get("url") or "").rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise HTTPException(400, "Enter an address starting with http:// or https://")
        key = None
        if body.get("credential"):
            key = (cfg.credentials.get(body["credential"]) or {}).get("key")
        elif body.get("name") in router.backend_cfg:
            key = (auth_headers(router.backend_cfg[body["name"]], cfg).get("authorization") or "")[7:] or None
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
        body = await body_of(request)
        if not name or set(name) - NAME_OK:
            raise HTTPException(400, "Names use lower-case letters, digits, - and _ only.")
        if not str(body.get("url", "")).startswith(("http://", "https://")):
            raise HTTPException(400, "Enter an address starting with http:// or https://")
        if body.get("credential") and body["credential"] not in cfg.credentials:
            raise HTTPException(400, "That API key no longer exists. Choose another in the list.")
        existing = router.backend_cfg.get(name)
        fields = {k: body[k] for k in CONNECTOR_FIELDS if k in body}
        for k, (low, whole) in NUMBERS.items():
            if fields.get(k) is not None:
                fields[k] = number(fields[k], k.replace("_", " ").capitalize(), low, whole=whole)
        if fields.get("tier") not in (None, "own", "partner"):
            raise HTTPException(400, "Tier must be own or partner.")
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
