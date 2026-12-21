"""Does Humboldt add up with engine-side KV tiers (LMCache-style CPU memory, a
site-shared store, and CacheBlend-style chunk reuse)?

    python -m bench.tiers_test        # writes results/tiers_test.json

Same 32-GPU fleet and busy-hour load as the pressure test. Engine profiles:
  prefix   vLLM prefix caching only (today's default)
  cpu      + 1.5M tokens of CPU memory per GPU (~200 GB DRAM for an 8B model)
  site     + a 50M-token store shared by each site's GPUs, loaded at ~100 Gb/s
  blend    + reuse of cached chunks at any position in the prompt
"""
from __future__ import annotations

import json
import statistics
from multiprocessing import Pool
from pathlib import Path

from humboldt import workloads
from humboldt.catalog import estimate
from humboldt.sim import fleet, simulate, summarise

BASE = {k: v for k, v in estimate("H100-80G", "meta-llama/Llama-3.1-8B-Instruct").items()
        if k in ("slots", "prefill_tps", "decode_tps", "cache_tokens")}
PROFILES = {
    "prefix": {},
    "cpu": {"cpu_cache_tokens": 1_500_000},
    "site": {"cpu_cache_tokens": 1_500_000, "site_cache_tokens": 50_000_000},
    "blend": {"cpu_cache_tokens": 1_500_000, "site_cache_tokens": 50_000_000, "blend": True},
}
ROUTERS = [("geo_least_loaded", {}, True), ("cache_aware_local", {}, True),
           ("humboldt_tier_blind", {}, False), ("humboldt", {}, True)]
MIXES = ["mixed", "mixed_rag"]


def run(job):
    prof, (router, kw, sees), mix, seed, rate = job
    p = dict(PROFILES[prof])
    site_tokens = p.pop("site_cache_tokens", 0)
    workloads.REGIONS.clear()
    workloads.REGIONS.update({"london": 0.40, "frankfurt": 0.25, "virginia": 0.35})
    cl = fleet({"london": 16, "virginia": 16}, site_cache_tokens=site_tokens, **BASE, **p)
    pol = "humboldt" if router.startswith("humboldt") else router
    m = summarise(simulate(workloads.generate(mix, rate, 180, seed=seed), pol, cl, policy_kwargs=kw,
                           router_sees_tiers=sees).records)
    return {k: m[k] for k in ("ttft_p95_s", "ttft_p99_s", "cache_hit_rate", "slo_attainment", "queue_p95_s", "gpu_s_per_1k_req")}


def main():
    jobs = [(prof, r, mix, s, 18.0) for prof in PROFILES for r in ROUTERS for mix in MIXES for s in (21, 22)]
    with Pool() as pool:
        res = pool.map(run, jobs)
    out, i = {}, 0
    for prof in PROFILES:
        for r in ROUTERS:
            for mix in MIXES:
                ms = res[i:i + 2]
                i += 2
                out.setdefault(mix, {}).setdefault(prof, {})[r[0]] = {k: statistics.fmean(m[k] for m in ms) for k in ms[0]}
    Path("results").mkdir(exist_ok=True)
    Path("results/tiers_test.json").write_text(json.dumps(out, indent=1))
    for mix in MIXES:
        print(f"\n{mix}: p95 / p99 / rebuilt / within 2 s")
        for prof in PROFILES:
            print(f"  {prof:7}", " | ".join(
                f"{r[0]}: {v['ttft_p95_s']:.2f}/{v['ttft_p99_s']:.2f}/{(1 - v['cache_hit_rate']) * 100:.0f}%/{v['slo_attainment'] * 100:.0f}%"
                for r in ROUTERS for v in [out[mix][prof][r[0]]]))


if __name__ == "__main__":
    main()
