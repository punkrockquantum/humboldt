"""Whole-workflow measurement: a workflow is one task made of many calls, possibly by several agents.

Clients opt in with an `X-Workflow-Id` header, and report the end with POST /v1/workflows/complete.
Humboldt sees calls, not answers: whether a task succeeded is only known if the client says so, and
dependencies between calls are never guessed. Without the header, each session is its own workflow
for splitting and statistics, and no completion time is claimed. Only a hash of the id is kept.
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict

from .stats import pct


def key_of(workflow_id: str) -> str:
    return "wf-" + hashlib.blake2b(workflow_id.encode(), digest_size=12).hexdigest()


class Workflows:
    def __init__(self, cap: int = 20_000):
        self.open: OrderedDict = OrderedDict()
        self.cap, self.since = cap, time.time()

    def start_call(self, key: str, arm: str, now: float) -> None:
        w = self.open.get(key)
        if w is None:
            self.open[key] = w = {"arm": arm, "t0": now, "calls": 0, "mixed": False}
            while len(self.open) > self.cap:
                self.open.popitem(last=False)
        elif w["arm"] != arm:
            w["mixed"] = True        # the rollout changed mid-workflow: belongs to neither side
        self.open.move_to_end(key)
        w["calls"] += 1

    def complete(self, key: str, success, now: float, arms: dict, time_scale: float = 1.0) -> dict | None:
        w = self.open.pop(key, None)
        if w is None:
            return None
        took = (now - w["t0"]) / time_scale
        if not w["mixed"] and w["arm"] in arms:
            arms[w["arm"]].workflows.append((took, w["calls"], success))
        return {"seconds": round(took, 3), "calls": w["calls"], "counted": not w["mixed"]}

    def reset(self) -> None:
        self.open.clear()
        self.since = time.time()

    def summary(self, arms: dict, fleet_usd_per_hour: float = 0.0, time_scale: float = 1.0) -> dict:
        out = {"open": len(self.open), "arms": {}}
        ok_total = 0
        for name, a in arms.items():
            ws = list(a.workflows)
            if ws:
                ok = sum(1 for w in ws if w[2] is True)
                known = sum(1 for w in ws if w[2] is not None)
                ok_total += ok
                out["arms"][name] = {"completed": len(ws), "succeeded": ok, "outcome_reported": known,
                                     "time_p50_s": pct([w[0] for w in ws], 50), "time_p95_s": pct([w[0] for w in ws], 95),
                                     "calls_mean": sum(w[1] for w in ws) / len(ws)}
        hours = (time.time() - self.since) / time_scale / 3600
        if fleet_usd_per_hour and ok_total:
            # for the whole fleet: both sides of a split share the same GPUs, so it cannot be divided honestly
            out["fleet_usd_per_successful_workflow"] = fleet_usd_per_hour * hours / ok_total
        return out
