"""Pressure test of the console's fleet-scale claims.

    python -m bench.pressure_test            # writes results/pressure_test.json and .md

1. Seeds: the busy-hour comparison repeated over five independent traffic samples.
2. Stronger baselines: sticky sessions, and cache-aware routing within the nearest
   site (roughly what open-source KV-aware routers do inside one cluster).
3. Sensitivity: GPU prefill speed, cache size, decode speed, traffic mix and
   where callers are.
4. Capacity: the highest load each policy holds before requests queue, on a
   finer grid and more seeds.
"""
from __future__ import annotations

import json
import statistics
from multiprocessing import Pool
from pathlib import Path

from humboldt import workloads
from humboldt.catalog import estimate
from humboldt.sim import fleet, pct, simulate, summarise

POLICIES = ["geo_least_loaded", "session_affinity", "cache_aware_local", "humboldt"]
LABEL = {"geo_least_loaded": "Typical: nearest site, least loaded", "session_affinity": "Sticky sessions",
         "cache_aware_local": "Cache-aware, nearest site only (llm-d / Dynamo style)", "humboldt": "Humboldt"}
RATE, DURATION = 18.0, 180.0
BASE = {k: v for k, v in estimate("H100-80G", "meta-llama/Llama-3.1-8B-Instruct").items()
        if k in ("slots", "prefill_tps", "decode_tps", "cache_tokens")}


def run(job):
    policy, seed, rate, variant = job
    spec = dict(BASE)
    mix, regions = "mixed", None
    for k, v in variant.items():
        if k in spec:
            spec[k] = spec[k] * v
        elif k == "mix":
            mix = v
        elif k == "regions":
            regions = v
    if regions:
        workloads.REGIONS.clear()
        workloads.REGIONS.update(regions)
    else:
        workloads.REGIONS.clear()
        workloads.REGIONS.update({"london": 0.40, "frankfurt": 0.25, "virginia": 0.35})
    cl = fleet({"london": 16, "virginia": 16}, **spec)
    recs = simulate(workloads.generate(mix, rate, DURATION, seed=seed), policy, cl).records
    m = summarise(recs)
    t = [r.ttft_s for r in recs]
    m["ttft_p999_s"] = pct(t, 99.9)
    return m


def agg(ms, key):
    v = [m[key] for m in ms]
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v)}


def main():
    out = {"rate": RATE, "fleet": "32 x H100 80GB, Llama 3.1 8B, London 16 + Virginia 16", "base_spec": BASE}
    with Pool() as pool:
        # 1 + 2: seeds and baselines
        seeds = [21, 22, 23, 24, 25]
        jobs = [(p, s, RATE, {}) for p in POLICIES for s in seeds]
        res = pool.map(run, jobs)
        head = {}
        for i, p in enumerate(POLICIES):
            ms = res[i * len(seeds):(i + 1) * len(seeds)]
            head[p] = {k: agg(ms, k) for k in ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "ttft_p999_s",
                                                "cache_hit_rate", "slo_attainment", "queue_p95_s", "gpu_s_per_1k_req")}
        out["headline"] = head
        print("headline done", flush=True)

        # 3: sensitivity
        variants = {
            "base": {}, "prefill_x0.5": {"prefill_tps": 0.5}, "prefill_x2": {"prefill_tps": 2},
            "prefill_x4": {"prefill_tps": 4}, "cache_x0.25": {"cache_tokens": 0.25}, "cache_x4": {"cache_tokens": 4},
            "decode_x2": {"decode_tps": 2}, "mix_chat": {"mix": "chat"}, "mix_agent": {"mix": "agent"},
            "mix_rag": {"mix": "rag"}, "mix_single": {"mix": "single"},
            "callers_london_heavy": {"regions": {"london": 0.7, "frankfurt": 0.2, "virginia": 0.1}},
        }
        pols = ["geo_least_loaded", "cache_aware_local", "humboldt"]
        jobs = [(p, s, RATE, v) for name, v in variants.items() for p in pols for s in (21, 22)]
        res = pool.map(run, jobs)
        sens, i = {}, 0
        for name in variants:
            sens[name] = {}
            for p in pols:
                ms = res[i:i + 2]
                i += 2
                sens[name][p] = {k: statistics.fmean(m[k] for m in ms) for k in
                                 ("ttft_p95_s", "ttft_p99_s", "cache_hit_rate", "slo_attainment", "queue_p95_s")}
        out["sensitivity"] = sens
        print("sensitivity done", flush=True)

        # 4: capacity, queue p95 <= 0.5 s, mean of 3 seeds
        rates = list(range(12, 31))
        jobs = [(p, s, r, {}) for p in POLICIES for r in rates for s in (31, 32, 33)]
        res = pool.map(run, jobs)
        cap, curves, i = {}, {}, 0
        for p in POLICIES:
            curves[p] = []
            for r in rates:
                ms = res[i:i + 3]
                i += 3
                curves[p].append({"rate": r, "queue_p95_s": statistics.fmean(m["queue_p95_s"] for m in ms),
                                  "ttft_p99_s": statistics.fmean(m["ttft_p99_s"] for m in ms)})
            ok = [c["rate"] for c in curves[p] if c["queue_p95_s"] <= 0.5]
            first_fail = next((c["rate"] for c in curves[p] if c["queue_p95_s"] > 0.5), None)
            cap[p] = max([r for r in ok if first_fail is None or r < first_fail], default=0)
        out["capacity"] = cap
        out["capacity_curves"] = curves
    Path("results").mkdir(exist_ok=True)
    Path("results/pressure_test.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"capacity": cap}, indent=1))


if __name__ == "__main__":
    main()
