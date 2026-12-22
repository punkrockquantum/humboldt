"""What the gateway is doing: statistics, decisions, trust facts and market data."""
from __future__ import annotations

import asyncio
import json
import os
import sys

from fastapi import FastAPI, HTTPException, Request

from .. import examples as EX
from .. import feeds as F
from ..auth import auth_path
from ..config import _secrets_path, save_config
from ..stats import bootstrap_diff
from .router import Router
from .web import body_of, guard, number


def register(app: FastAPI, router: Router) -> None:
    cfg, auth = router.cfg, app.state.auth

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
            out["ab_ttft_p95_change"] = bootstrap_diff(router.arms[ab.control_policy].samples("ttft")[0],
                                                       router.arms[cfg.policy].samples("ttft")[0])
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

    @app.get("/humboldt/trust", dependencies=guard)
    async def trust():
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
            "retention": ("Hashes and decisions are in memory only. During a pilot, timings are also saved to a file beside the "
                          "config, so a restart does not lose the measurement." if cfg.rollout else
                          "In memory only. Restarting the gateway clears hashes, decisions and timings."),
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
        m = router.market or {}
        return {"settings": {k: v for k, v in (cfg.feeds or {}).items()},
                "fetched_at": m.get("fetched_at"), "errors": m.get("errors", {}),
                "providers": m.get("openrouter", []), "gpus_cheapest": F.cheapest_by_gpu(m.get("gpus", [])),
                "gpu_offers": len(m.get("gpus", [])), "carbon_uk": m.get("carbon_uk", [])}

    @app.put("/humboldt/feeds", dependencies=guard)
    async def put_feeds(request: Request):
        body = await body_of(request)
        models = [str(x).strip() for x in body.get("openrouter_models", []) if str(x).strip()]
        for cid in (body.get("openrouter_credential"), body.get("shadeform_credential")):
            if cid and cid not in cfg.credentials:
                raise HTTPException(400, "That API key no longer exists. Choose another in the list.")
        cfg.feeds = {"enabled": bool(body.get("enabled")), "openrouter_models": models[:20],
                     "openrouter_credential": body.get("openrouter_credential") or None,
                     "shadeform_credential": body.get("shadeform_credential") or None,
                     "carbon": bool(body.get("carbon", True)), "refresh_s": number(body.get("refresh_s", 300), "The refresh time", 60, whole=True)}
        save_config(cfg)
        if cfg.feeds["enabled"]:
            key = lambda cid: (cfg.credentials.get(cid) or {}).get("key") if cid else None
            router.market = await F.fetch_all(request.app.state.client, models, key(cfg.feeds["openrouter_credential"]),
                                              key(cfg.feeds["shadeform_credential"]), cfg.feeds["carbon"])
        return await get_market()

    # ---- examples: re-run one here, to check the published figures
    running = asyncio.Lock()

    @app.post("/humboldt/examples/run", dependencies=guard)
    async def run_example(request: Request):
        case = str((await body_of(request)).get("case", ""))
        if case not in EX.cases():
            raise HTTPException(404, "No example with that name.")
        if running.locked():
            raise HTTPException(409, "Another example is running. Try again in a few seconds.")
        async with running:                 # in a process of its own, so live traffic is not slowed
            p = await asyncio.create_subprocess_exec(sys.executable, "-m", "humboldt.examples", "run", case,
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                out, _ = await asyncio.wait_for(p.communicate(), 180)
                return json.loads(out)
            except (asyncio.TimeoutError, ValueError):
                raise HTTPException(500, "The example did not finish. Run it from a terminal to see why: "
                                         f"humboldt examples run {case}")
            finally:
                if p.returncode is None:
                    p.kill()
