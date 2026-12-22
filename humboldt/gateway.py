"""Humboldt gateway: an OpenAI-compatible router for inference servers.

    humboldt serve --config config/example.yaml --port 8000

Clients point their OpenAI SDK base_url at the gateway. Optional headers:
  X-Session-Id       keeps a conversation's identity stable (else derived from its opening)
  X-Workflow-Id      groups the calls of one task, across sessions and agents
  X-Client-Region    where the caller is (else the gateway's default region)
  X-Humboldt-Policy  force a policy for one request (only if allow_policy_override)

No prompt or reply text is stored: only one-way block hashes, token counts and timings.
The parts live in humboldt.server; this file puts them together.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse

from .auth import AuthStore, auth_path
from .config import GatewayConfig, load_config
from .server import accounts, background, connectors, inference, insight, pilot, routing
from .server.router import Router

UI_FILE = Path(__file__).parent / "ui" / "index.html"
UI_HEADERS = {
    "cache-control": "no-store", "x-frame-options": "DENY", "referrer-policy": "no-referrer",
    "content-security-policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                               "font-src data:; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"}


def create_app(cfg: GatewayConfig, auth: AuthStore | None = None) -> FastAPI:
    router = Router(cfg)
    auth = auth or AuthStore(auth_path(cfg.config_path))

    @asynccontextmanager
    async def lifespan(app):
        app.state.client = httpx.AsyncClient(timeout=cfg.request_timeout_s,
                                             limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200))
        router.load_results()
        tasks = [asyncio.create_task(background.feeds_loop(router, app.state.client)),
                 asyncio.create_task(background.save_loop(router))]
        if cfg.scrape_interval_s > 0:
            tasks.append(asyncio.create_task(background.scrape_loop(router, app.state.client)))
        if auth.setup_code:
            print(f"\n  Humboldt console: open /ui and create the admin account with setup code {auth.setup_code}\n", flush=True)
        yield
        for t in tasks:
            t.cancel()
        router.save_results()
        await app.state.client.aclose()

    app = FastAPI(title="Humboldt", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router, app.state.auth = router, auth

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "backends": {s.name: s.healthy for s in router.states}}

    @app.get("/")
    async def root():
        return RedirectResponse("/ui")

    @app.get("/ui")
    async def ui():
        return FileResponse(UI_FILE, media_type="text/html", headers=UI_HEADERS)

    for part in (inference, accounts, connectors, routing, pilot, insight):
        part.register(app, router)
    return app


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser(prog="humboldt serve", description="Run the gateway and its console.")
    ap.add_argument("--config", default="config/example.yaml")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--time-scale", type=float, default=None, help="demos only; match the simulated servers")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.time_scale:
        cfg.time_scale = a.time_scale
    uvicorn.run(create_app(cfg), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
