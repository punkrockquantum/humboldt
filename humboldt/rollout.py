"""Safe adoption: shadow mode, canary with an automatic safety switch, and the pilot verdict.

Modes (config `rollout.mode`):
  shadow   every request goes the customer's current way (the control policy); Humboldt
           decides in parallel and records what it would have done, touching nothing
  canary   a small share of conversations (default 5%) is routed by Humboldt, the rest
           by the control policy, split by session so no conversation flips
  split    the same at a larger share, for the pilot measurement (default 50%)
  full     Humboldt routes everything
  stopped  the safety switch tripped or someone pressed Stop: everything goes the
           control way until a person resumes

The safety switch trips when, with enough requests on both sides, Humboldt's p95 time
to first token is worse than the control's by more than the allowed margin, or its
error rate is above the limit. Individual requests that fail are retried on another
server either way.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque

from .stats import pct
from .stats import bootstrap_diff, by_session, cluster_bootstrap_diff

ERROR_CHECK_AFTER = 50           # attempts on Humboldt's side before its error rate is judged
DEFAULTS = {"mode": "full", "canary_pct": 5, "split_pct": 50, "control_policy": "geo_round_robin",
            "guardrail": {"max_p95_regression_pct": 20, "max_error_rate_pct": 2, "min_requests": 200,
                          "min_conversations": 20}}
# measure -> (which samples, percentile or None for the mean)
METRICS = {"ttft_p50": ("ttft", 50), "ttft_p95": ("ttft", 95), "ttft_p99": ("ttft", 99),
           "response_mean": ("e2e", None), "workflow_p50": ("workflow", 50)}
METRIC_NAMES = {"ttft_p50": "Median time to first token", "ttft_p95": "p95 time to first token",
                "ttft_p99": "p99 time to first token", "response_mean": "Mean full response time",
                "workflow_p50": "Median workflow completion time"}


def settings(cfg) -> dict:
    r = {**DEFAULTS, **(cfg.rollout or {})}
    r["guardrail"] = {**DEFAULTS["guardrail"], **((cfg.rollout or {}).get("guardrail") or {})}
    return r


def arm(cfg, session_key: str) -> tuple[str, bool]:
    """Policy that routes this request, and whether to also record a shadow decision."""
    r = settings(cfg)
    mode, control = r["mode"], r["control_policy"]
    if mode in ("shadow", "stopped"):
        return control, mode == "shadow"
    if mode in ("canary", "split"):
        share = r["canary_pct"] if mode == "canary" else r["split_pct"]
        bucket = int(hashlib.sha1(session_key.encode()).hexdigest(), 16) % 100
        return (cfg.policy if bucket < share else control), False
    return cfg.policy, False


class Shadow:
    """What Humboldt would have done, compared on the same estimator for both choices."""

    def __init__(self, maxlen: int = 20_000):
        self.n = 0
        self.differ = 0
        self.est_control = deque(maxlen=maxlen)
        self.est_humboldt = deque(maxlen=maxlen)
        self.cross_site = 0

    def add(self, control_backend, humboldt_backend, est_control, est_humboldt, cross_site):
        self.n += 1
        if control_backend != humboldt_backend:
            self.differ += 1
        if cross_site:
            self.cross_site += 1
        self.est_control.append(est_control)
        self.est_humboldt.append(est_humboldt)

    def summary(self) -> dict:
        if not self.n:
            return {"requests": 0}
        c, h = list(self.est_control), list(self.est_humboldt)
        return {"requests": self.n, "would_route_differently_pct": round(100 * self.differ / self.n, 1),
                "would_move_to_other_site_pct": round(100 * self.cross_site / self.n, 2),
                "estimated_ttft_p95_control_s": round(pct(c, 95), 3), "estimated_ttft_p95_humboldt_s": round(pct(h, 95), 3),
                "note": "Estimates from Humboldt's own model of each server, not measurements. Canary measures the real effect."}


def _groups(arm, cap_samples: int = 6000, seed: int = 1, kind: str = "ttft") -> list:
    """The arm's samples grouped by conversation, thinned to whole conversations if very large."""
    import random
    groups = [[w[0]] for w in arm.workflows] if kind == "workflow" else \
        by_session(*arm.samples(kind))
    if sum(map(len, groups)) > cap_samples:
        rng = random.Random(seed)
        rng.shuffle(groups)
        out, n = [], 0
        for g in groups:
            if n >= cap_samples:
                break
            out.append(g); n += len(g)
        groups = out
    return groups


def check_guardrail(cfg, arms: dict) -> str | None:
    """Reason to stop, or None. Only in canary or split mode, and only with enough evidence.

    Latency trips only when Humboldt is worse than the limit with 90% confidence, resampling
    whole conversations; a handful of unlucky long conversations on one side cannot trip it."""
    r = settings(cfg)
    if r["mode"] not in ("canary", "split"):
        return None
    g = r["guardrail"]
    t, c = arms.get(cfg.policy), arms.get(r["control_policy"])
    # errors first, counting failures as evidence: a side that fails everything never completes a request
    if t and t.requests + t.errors >= ERROR_CHECK_AFTER:
        rate = lambda a: 100 * a.errors / max(1, a.requests + a.errors) if a else 0.0
        if rate(t) > g["max_error_rate_pct"] and rate(t) > rate(c):
            return (f"Humboldt's error rate reached {rate(t):.1f}%, above the {g['max_error_rate_pct']}% limit "
                    f"(current setup: {rate(c):.1f}%)")
    if not t or not c or t.requests < g["min_requests"] or c.requests < g["min_requests"]:
        return None
    tg, cg = _groups(t), _groups(c)
    if min(len(tg), len(cg)) < int(g.get("min_conversations", 20)):
        return None
    d = cluster_bootstrap_diff(cg, tg, p=95, n=200, level=0.90)
    limit = g["max_p95_regression_pct"] / 100
    if d["ci_low"] > limit:
        return (f"Humboldt's p95 time to first token was {d['relative_change'] * 100:.0f}% worse than the current "
                f"setup's (90% range {d['ci_low'] * 100:.0f}% to {d['ci_high'] * 100:.0f}% worse), above the "
                f"{g['max_p95_regression_pct']:g}% limit")
    return None


def trip(cfg, reason: str) -> None:
    r = dict(cfg.rollout or {})
    r["previous_mode"] = r.get("mode", "full")
    r["mode"] = "stopped"
    r["stopped"] = {"reason": reason, "at": time.time()}
    cfg.rollout = r


def pilot_verdict(cfg, arms: dict) -> dict:
    """Live verdict against the agreed criteria: met, not met, or not yet decided."""
    plan = cfg.pilot or {}
    if not plan.get("metric"):
        return {"status": "no plan", "detail": "Agree the success criteria first."}
    kind, p = METRICS[plan["metric"]]
    control = settings(cfg)["control_policy"]
    t, c = arms.get(cfg.policy), arms.get(control)
    need = int(plan.get("min_requests", 2000))
    if not t or not c or min(t.requests, c.requests) < need:
        have = min(t.requests if t else 0, c.requests if c else 0)
        return {"status": "collecting", "detail": f"{have:,} of {need:,} requests per side so far."}
    cg, tg = _groups(c, 8000, kind=kind), _groups(t, 8000, kind=kind)
    unit = "completed workflows" if kind == "workflow" else "conversations"
    need_conv = int(plan.get("min_conversations", 30))
    if min(len(cg), len(tg)) < need_conv:
        return {"status": "collecting", "detail": f"{min(len(cg), len(tg)):,} of {need_conv:,} {unit} per side so far."}
    d = cluster_bootstrap_diff(cg, tg, p=p, n=400, level=0.95)
    d["ci95_low"], d["ci95_high"] = d["ci_low"], d["ci_high"]
    target = -abs(float(plan.get("target_improvement_pct", 20))) / 100
    def value(arm):
        v = [w[0] for w in arm.workflows] if kind == "workflow" else arm.samples(kind)[0]
        return sum(v) / len(v) if p is None else pct(v, p)

    out = {"metric": plan["metric"], "metric_name": METRIC_NAMES[plan["metric"]], "target_change": target, "change": d["relative_change"],
           "ci95": [d["ci95_low"], d["ci95_high"]], "control_value_s": value(c),
           "humboldt_value_s": value(t), "requests_per_side": min(t.requests, c.requests),
           "conversations_per_side": min(len(cg), len(tg)), "method": "bootstrap over whole conversations"}
    if d["relative_change"] <= target and d["ci95_high"] < 0:
        out.update(status="met", detail="Improvement at or beyond the target, and the whole 95% range is an improvement.")
    elif d["ci95_low"] > target:
        out.update(status="not met", detail="The 95% range excludes the target improvement.")
    else:
        out.update(status="undecided", detail="The 95% range still includes both outcomes. Keep collecting.")
    return out
