"""Rollout, safety switch, success criteria and the pilot report."""
from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from .. import rollout as RO
from ..config import save_config
from ..pilot_report import render
from ..policy import POLICIES
from .router import Router
from .web import body_of, guard, number


def register(app: FastAPI, router: Router) -> None:
    cfg = router.cfg

    def rollout_view():
        r = RO.settings(cfg)
        return {**r, "policy": cfg.policy, "shadow": router.shadow.summary(),
                "arms": {k: v.summary() for k, v in router.arms.items()}}

    @app.get("/humboldt/rollout", dependencies=guard)
    async def get_rollout():
        return rollout_view()

    @app.put("/humboldt/rollout", dependencies=guard)
    async def put_rollout(request: Request):
        body = await body_of(request)
        r = {**RO.settings(cfg)}
        if "mode" in body:
            if body["mode"] not in ("shadow", "canary", "split", "full", "stopped"):
                raise HTTPException(400, "Mode must be shadow, canary, split, full or stopped.")
            r["mode"] = body["mode"]
            r.pop("stopped", None)
        for k in ("canary_pct", "split_pct"):
            if k in body:
                r[k] = number(body[k], "The share of traffic", 1, 100, whole=True)
        if "control_policy" in body:
            if body["control_policy"] not in POLICIES or body["control_policy"] == cfg.policy:
                raise HTTPException(400, "Choose a different policy for the current setup.")
            r["control_policy"] = body["control_policy"]
        if "guardrail" in body:
            g = {**r["guardrail"], **(body["guardrail"] if isinstance(body["guardrail"], dict) else {})}
            r["guardrail"] = {"max_p95_regression_pct": number(g["max_p95_regression_pct"], "The latency limit", 1),
                              "max_error_rate_pct": number(g["max_error_rate_pct"], "The error limit", 0.1, 100),
                              "min_requests": number(g["min_requests"], "The minimum number of requests", 50, whole=True),
                              "min_conversations": number(g["min_conversations"], "The minimum number of conversations", 5, whole=True)}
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
        b = await body_of(request)
        if b.get("metric") not in RO.METRICS:
            raise HTTPException(400, "Metric must be one of: " + ", ".join(RO.METRICS) + ".")
        cfg.pilot = {"customer": str(b.get("customer", ""))[:120], "metric": b["metric"],
                     "target_improvement_pct": number(b.get("target_improvement_pct", 20), "The target", 1, 90),
                     "min_requests": number(b.get("min_requests", 5000), "The minimum number of requests", 500, whole=True),
                     "start": str(b.get("start", ""))[:20], "end": str(b.get("end", ""))[:20],
                     "pilot_fee": str(b.get("pilot_fee", ""))[:60], "conversion": str(b.get("conversion", ""))[:400],
                     "agreed_at": time.time()}
        save_config(cfg)
        return {"plan": cfg.pilot, "verdict": RO.pilot_verdict(cfg, router.arms)}

    @app.get("/humboldt/pilot/report", dependencies=guard, include_in_schema=False)
    async def pilot_report():
        return HTMLResponse(render(cfg, router, RO.pilot_verdict(cfg, router.arms)),
                            headers={"content-security-policy": "default-src 'none'; style-src 'unsafe-inline'"})
