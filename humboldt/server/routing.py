"""Routing settings: policy, targets, network times and data residency."""
from __future__ import annotations

import copy

from fastapi import FastAPI, HTTPException, Request

from ..config import ABConfig, save_config
from ..policy import POLICIES
from .router import Router
from .web import body_of, guard, number


def register(app: FastAPI, router: Router) -> None:
    cfg = router.cfg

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
        body = await body_of(request)
        fields = ("policy", "ttft_slo_s", "load_weight", "default_region", "ab_test", "rtt_ms", "data_residency", "site_cache_tokens")
        before = {k: copy.deepcopy(getattr(cfg, k)) for k in fields}
        try:
            apply(body)
        except Exception:                          # all or nothing: one bad value must not half-apply
            for k, v in before.items():
                setattr(cfg, k, v)
            raise
        router.view.rtt_ms = cfg.rtt_ms
        router.apply_residency()
        router.view.tiers = router.build_tiers() if cfg.site_cache_tokens != before["site_cache_tokens"] else router.view.tiers
        router.rebuild_policies()
        save_config(cfg)
        return routing_view()

    def apply(body: dict) -> None:
        if "policy" in body:
            if body["policy"] not in POLICIES:
                raise HTTPException(400, f"Unknown policy {body['policy']}")
            cfg.policy = body["policy"]
        if "ttft_slo_s" in body:
            cfg.ttft_slo_s = number(body["ttft_slo_s"], "The latency target", 0.1, 600)
        if "load_weight" in body:
            cfg.load_weight = number(body["load_weight"], "Load weight", 0, 100)
        if "default_region" in body:
            cfg.default_region = str(body["default_region"])
        if "ab_test" in body:
            ab = body["ab_test"]
            if ab.get("control_policy", cfg.ab_test.control_policy) not in POLICIES:
                raise HTTPException(400, "Unknown control policy")
            cfg.ab_test = ABConfig(bool(ab.get("enabled", cfg.ab_test.enabled)),
                                   number(ab.get("treatment_pct", cfg.ab_test.treatment_pct), "The share of traffic", 0, 100, whole=True),
                                   ab.get("control_policy", cfg.ab_test.control_policy))
        if "rtt_ms" in body:
            try:
                rows = [(str(r["region"]), str(r["site"]), r["ms"]) for r in body["rtt_ms"]]
            except (TypeError, KeyError):
                raise HTTPException(400, "Each network time needs a region, a site and a number of milliseconds.")
            cfg.rtt_ms.update({(r, s): number(ms, "Network time", 0, 10_000) for r, s, ms in rows})
        if "data_residency" in body:
            dr = body["data_residency"] or {}
            if not isinstance(dr, dict):
                raise HTTPException(400, "Data residency must list the allowed sites for each region.")
            sites = {b.site for b in cfg.backends}
            for region, allowed in dr.items():
                if not allowed:
                    raise HTTPException(400, f"Callers in {region} need at least one site they may use.")
                unknown = set(allowed) - sites
                if unknown:
                    raise HTTPException(400, f"Unknown site: {', '.join(sorted(unknown))}")
            cfg.data_residency = {r: sorted(a) for r, a in dr.items()}
        if "site_cache_tokens" in body:
            cfg.site_cache_tokens = number(body["site_cache_tokens"], "Site store size", 0, whole=True)
