"""Benchmark: baseline load balancers vs Humboldt, in simulation.

    python -m bench.run_sim                    # full run -> results/sim_results.json
    python -m bench.run_sim --quick            # smaller run for CI

Three experiments:
  1. Workloads at a fixed, moderate load, identical hardware for every policy.
  2. Capacity: the highest session rate each policy sustains within the TTFT SLO.
  3. Spillover: Humboldt with one partner GPU added, vs. the same fleet without.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from humboldt.sim import default_cluster, simulate, summarise
from humboldt.workloads import generate

BASELINES = ["round_robin", "least_loaded", "geo_round_robin"]
POLICIES = BASELINES + ["humboldt"]


def mean_metrics(runs: list[dict]) -> dict:
    keys = runs[0].keys()
    out = {k: statistics.fmean(r[k] for r in runs) for k in keys}
    if len(runs) > 1:
        out["ttft_p95_s_sd"] = statistics.stdev(r["ttft_p95_s"] for r in runs)
    return out


def run_point(mix, rate, policy, seeds, duration, slo, partner=False):
    runs = []
    for seed in seeds:
        sessions = generate(mix, rate, duration, seed=seed)
        res = simulate(sessions, policy, default_cluster(partner), ttft_slo_s=slo)
        runs.append(summarise(res.records, slo))
    return mean_metrics(runs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--slo", type=float, default=2.0, help="p95 TTFT target, seconds")
    ap.add_argument("--rate", type=float, default=1.0, help="sessions/s for experiment 1")
    ap.add_argument("--out", default="results/sim_results.json")
    a = ap.parse_args(argv)

    seeds = [1, 2] if a.quick else [1, 2, 3, 4, 5]
    duration = 120 if a.quick else 300
    rates = [0.5, 1.0, 1.5, 2.0, 2.5] if a.quick else [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
    t0 = time.time()

    workloads = {}
    for mix in ["mixed", "chat", "agent", "rag", "single"]:
        workloads[mix] = {p: run_point(mix, a.rate, p, seeds, duration, a.slo) for p in POLICIES}
        print(f"[workload] {mix:6} " + "  ".join(
            f"{p}={workloads[mix][p]['ttft_p95_s']:.2f}s" for p in POLICIES))

    sweep = {p: [] for p in POLICIES}
    for rate in rates:
        for p in POLICIES:
            m = run_point("mixed", rate, p, seeds, duration, a.slo)
            sweep[p].append({"rate": rate, **m})
        print(f"[capacity] rate {rate:.2f} " + "  ".join(
            f"{p}={sweep[p][-1]['ttft_p95_s']:.2f}s" for p in POLICIES))

    def max_rate(points):
        ok = [pt["rate"] for pt in points if pt["ttft_p95_s"] <= a.slo]
        return max(ok) if ok else 0.0

    capacity = {p: max_rate(sweep[p]) for p in POLICIES}

    spill_rate = capacity["humboldt"] + 0.5
    spillover = {
        "rate": spill_rate,
        "humboldt_4_gpus": run_point("mixed", spill_rate, "humboldt", seeds, duration, a.slo),
        "humboldt_4_plus_partner": run_point("mixed", spill_rate, "humboldt", seeds, duration, a.slo, partner=True),
        "best_baseline_4_gpus": run_point("mixed", spill_rate, "least_loaded", seeds, duration, a.slo),
    }

    cluster = default_cluster()
    result = {
        "generated_unix": int(time.time()),
        "runtime_s": round(time.time() - t0, 1),
        "config": {
            "slo_ttft_p95_s": a.slo, "rate_sessions_per_s": a.rate, "seeds": seeds,
            "duration_s": duration,
            "backends": [vars(b) for b in cluster.backends],
            "rtt_ms": {f"{k[0]}->{k[1]}": v for k, v in cluster.rtt_ms.items()},
            "block_tokens": cluster.block_tokens,
            "index_capacity_factor": cluster.index_capacity_factor,
        },
        "workloads": workloads,
        "capacity_sweep": sweep,
        "capacity_max_rate": capacity,
        "spillover": spillover,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(f"capacity at p95 <= {a.slo}s: " + ", ".join(f"{p}={v}" for p, v in capacity.items()))
    print(f"wrote {a.out} in {result['runtime_s']}s")


if __name__ == "__main__":
    main()
