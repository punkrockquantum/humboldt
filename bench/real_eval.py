"""Evaluation on real production traces.

    python scripts/fetch_traces.py        # once: downloads the traces into data/
    python -m bench.real_eval             # writes results/real_eval.json

Humboldt's first settings were fixed on synthetic traffic (those results: real_eval_v1.json).
Two terms were added on 21 December 2026 (delay caused to others, cold-start spreading), tuned
on Copilot minutes 30-60; this scores minutes 0-30 and the Mooncake traces. One earlier
variant (cold-start spreading alone) was also scored on those before the final choice, so
bench.holdout adds a test on sessions used nowhere else. The policy file's hash is recorded.

Fleet: 8 H100s (4 in London, 4 in Virginia) on the GPU model calibrated to NVIDIA's
published numbers, serving an 8B-class model in FP8. Routers:
  typical    nearest site, then least-loaded GPU (geo DNS + least-request balancer)
  llmd       llm-d's default scheduler, ported from source, one per site
  humboldt   Humboldt
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

from humboldt.engine import EngineParams
from humboldt.fleetsim import Fleet, simulate, summarise
from humboldt.traces import copilot, mooncake

ROUTERS = {"typical": "geo_least_loaded", "llmd": "llmd", "humboldt": "humboldt"}
BALANCED = {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
UNEVEN = {"london": 0.70, "frankfurt": 0.20, "virginia": 0.10}
EU_RESIDENCY = {"london": {"london"}, "frankfurt": {"london"}, "virginia": {"london", "virginia"}}
WINDOW = 900            # seconds of Copilot traffic per run (two windows: 0-15 and 15-30 minutes of the peak hour)
MOONCAKE_SPAN_S = 3536  # Mooncake traces cover just under an hour


def params():
    return EngineParams(**json.loads(Path("results/calibration.json").read_text())["fitted_fp8"])


def sessions(trace, window, shares, load):
    """window 0 or 1: two non-overlapping slices of each trace."""
    if trace == "copilot":
        ss = copilot(shares=shares, sample=load)
        lo, hi = window * WINDOW, (window + 1) * WINDOW
        out = [s for s in ss if lo <= s.start_s < hi]
        for s in out:
            s.start_s -= lo
        return out
    half = MOONCAKE_SPAN_S / 2            # the two halves of the hour-long trace
    return mooncake(trace, shares=shares, start_s=window * half, duration_s=half, speed=load)


def _key(job):
    name, tr, w, sh, ld, r, ex = job
    return [name, tr, w, ld, r, sorted(sh.items()), sorted((k, str(v)) for k, v in ex.items())]


def run(job):
    scenario, trace, window, shares, load, router, extra = job
    f = Fleet({"london": 4, "virginia": 4}, engine=params(), **extra)
    m = summarise(simulate(sessions(trace, window, shares, load), ROUTERS[router], f))
    return job, m


SCENARIOS = {
    # name: (trace, load, shares, fleet extras)
    "chat_balanced": ("conversation_trace", 4, BALANCED, {}),
    "chat_uneven": ("conversation_trace", 4, UNEVEN, {}),
    "tools_balanced": ("toolagent_trace", 2, BALANCED, {}),
    "tools_uneven": ("toolagent_trace", 2, UNEVEN, {}),
    "agents_balanced": ("copilot", 0.4, BALANCED, {}),
    "agents_uneven": ("copilot", 0.4, UNEVEN, {}),
    "agents_uneven_eu_residency": ("copilot", 0.4, UNEVEN, {"allowed_sites": EU_RESIDENCY}),
    "agents_balanced_tiers": ("copilot", 0.4, BALANCED, {"cpu_cache_tokens": 4_000_000, "site_cache_tokens": 100_000_000}),
    "agents_uneven_tiers": ("copilot", 0.4, UNEVEN, {"cpu_cache_tokens": 4_000_000, "site_cache_tokens": 100_000_000}),
    "chat_balanced_tiers": ("conversation_trace", 4, BALANCED, {"cpu_cache_tokens": 4_000_000, "site_cache_tokens": 100_000_000}),
}
KEYS = ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "reuse", "slo_attainment", "admission_wait_p95_s",
        "cross_site_share", "egress_usd_per_million_requests", "prefill_tokens_per_request", "requests", "model_s_per_conversation")


def main():
    t0 = time.time()
    jobs = [(name, tr, w, sh, ld, r, ex) for name, (tr, ld, sh, ex) in SCENARIOS.items() for w in (0, 1) for r in ROUTERS]
    cap_loads = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    cap_jobs = [("capacity", "copilot", w, BALANCED, ld, r, {}) for ld in cap_loads for w in (0, 1) for r in ROUTERS]
    raw = Path("results/real_eval_raw.jsonl")
    done = {}
    if raw.exists():                       # resume: keep runs already finished
        for line in raw.read_text().splitlines():
            j, m = json.loads(line)
            done[json.dumps(j, sort_keys=True, default=str)] = m
    todo = [j for j in jobs + cap_jobs if json.dumps(_key(j), sort_keys=True, default=str) not in done]
    with Pool() as pool, raw.open("a") as fh:
        for job, m in pool.imap_unordered(run, todo):
            done[json.dumps(_key(job), sort_keys=True, default=str)] = m
            fh.write(json.dumps([_key(job), m], default=str) + "\n")
            fh.flush()
    res = [(j, done[json.dumps(_key(j), sort_keys=True, default=str)]) for j in jobs + cap_jobs]
    out = {"policy_sha1": hashlib.sha1(Path("humboldt/policy.py").read_bytes()).hexdigest(),
           "fleet": "8 x H100 (4 London, 4 Virginia), GPU model calibrated to NVIDIA published numbers, FP8",
           "window_s": WINDOW, "scenarios": {}, "capacity": {}}
    for (name, tr, w, sh, ld, r, ex), m in res:
        if name == "capacity":
            out["capacity"].setdefault(r, {}).setdefault(str(ld), []).append(m)
        else:
            out["scenarios"].setdefault(name, {"trace": tr, "load": ld, "shares": sh,
                                               "extras": {k: ({r: sorted(x) for r, x in v.items()} if isinstance(v, dict) else v) for k, v in ex.items()}})
            out["scenarios"][name].setdefault(r, []).append({k: m.get(k) for k in KEYS})
    for name, sc in out["scenarios"].items():
        for r in ROUTERS:
            runs = sc[r]
            sc[r] = {k: statistics.fmean(x[k] for x in runs if x.get(k) is not None) for k in KEYS}
            sc[r]["windows"] = runs
    for r, by in out["capacity"].items():
        out["capacity"][r] = {ld: {"admission_wait_p95_s": statistics.fmean(m["admission_wait_p95_s"] for m in ms if m),
                                   "ttft_p99_s": statistics.fmean(m["ttft_p99_s"] for m in ms if m)} for ld, ms in by.items()}
        loads = sorted(out["capacity"][r].items(), key=lambda kv: float(kv[0]))
        for target in (2.5, 3.0):
            # highest load before the slowest 1% of responses first exceed the target
            best = 0.0
            for ld, v in loads:
                if v["ttft_p99_s"] > target:
                    break
                best = float(ld)
            out["capacity"][r][f"max_load_p99_under_{target}s"] = best
    out["runtime_s"] = round(time.time() - t0)
    Path("results/real_eval.json").write_text(json.dumps(out, indent=1))
    for name, sc in out["scenarios"].items():
        print(f"{name:28}", " | ".join(f"{r}: p95 {sc[r]['ttft_p95_s']:.2f} p99 {sc[r]['ttft_p99_s']:.2f} reuse {sc[r]['reuse']:.2f} "
                                       f"wait {sc[r]['admission_wait_p95_s']:.2f} x-site {sc[r]['cross_site_share']:.2f}" for r in ROUTERS))
    for target in (2.5, 3.0):
        print(f"capacity, share of Copilot peak-hour sessions 8 GPUs carry with p99 under {target} s:",
              {r: out["capacity"][r][f"max_load_p99_under_{target}s"] for r in ROUTERS})
    print("runtime", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
