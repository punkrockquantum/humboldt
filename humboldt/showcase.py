"""Data for the console's routing comparison: a replay of the fleet simulator.

    python -m humboldt.showcase          # writes humboldt/ui/showcase.json (about a minute)

A production-scale fleet: 32 H100s serving Llama 3.1 8B on vLLM with prefix
caching switched on everywhere (today's standard setup), 16 in London and 16 in
Virginia, with callers in London, Frankfurt and Virginia. Both sides receive the
identical stream of conversations at busy-hour load.

Typical routing is nearest site, then least loaded: geo DNS in front of an Envoy
or Kubernetes least-request balancer. That is stronger than plain round robin.
"""
from __future__ import annotations

import json
import random
import statistics
from bisect import bisect_left, bisect_right
from pathlib import Path

from .catalog import estimate
from .sim import fleet, pct, simulate, summarise
from .workloads import generate

SITES = {"london": 16, "virginia": 16}
REGIONS = ["london", "frankfurt", "virginia"]
RATE = 18.0               # new conversations per second: a busy hour for this fleet
DURATION = 200.0          # seconds of arrivals simulated
WINDOW = (50, 170)        # the two minutes replayed, after the fleet has warmed up
SLO = 2.0
BASELINE = "geo_least_loaded"
PARTICLES_PER_S = 34
OUT = Path(__file__).parent / "ui" / "showcase.json"


def cluster():
    e = estimate("H100-80G", "meta-llama/Llama-3.1-8B-Instruct")
    spec = {k: e[k] for k in ("slots", "prefill_tps", "decode_tps", "cache_tokens")}
    return fleet(SITES, **spec), spec


def digit(x: float) -> str:
    return str(max(0, min(9, int(round(x * 9)))))


def side(records, names, spec, seed):
    t0, t1 = WINDOW
    n = t1 - t0
    idx = {name: i for i, name in enumerate(names)}
    busy = [[0.0] * len(names) for _ in range(n)]
    rebuild = [[0.0] * len(names) for _ in range(n)]

    def spread(arr, gi, a, b):
        a, b = max(a, t0), min(b, t1)
        s = int(a)
        while s < b:
            e = min(b, s + 1)
            arr[s - t0][gi] += e - max(a, s)
            s += 1

    for r in records:
        gi = idx[r.backend]
        spread(busy, gi, r.t_start, r.t_done)
        spread(rebuild, gi, r.t_start, r.t_start + r.prefill_s)

    slots = spec["slots"]
    util = ["".join(digit(busy[s][g] / slots) for g in range(len(names))) for s in range(n)]
    reb = ["".join(digit(rebuild[s][g] / busy[s][g] if busy[s][g] > 1e-6 else 0) for g in range(len(names)))
           for s in range(n)]

    by_sent = sorted(records, key=lambda r: r.t_sent)
    sent = [r.t_sent for r in by_sent]
    arrivals = sorted(r.t_start - r.queue_s for r in records)
    starts = sorted(r.t_start for r in records)
    series = []
    for s in range(n):
        t = t0 + s + 1
        win = by_sent[bisect_left(sent, t - 10):bisect_left(sent, t)]
        tt = [r.ttft_s for r in win]
        prompt = sum(r.prompt_tokens for r in win) or 1
        waiting = bisect_right(arrivals, t) - bisect_right(starts, t)
        series.append({
            "p95": round(pct(tt, 95), 2) if tt else None,
            "p99": round(pct(tt, 99), 2) if tt else None,
            "rebuilt": round(1 - sum(r.cached_tokens for r in win) / prompt, 3),
            "slo": round(sum(1 for x in tt if x <= SLO) / len(tt), 3) if tt else None,
            "rps": round(len(win) / 10, 1),
            "waiting": max(0, waiting),
        })

    rng = random.Random(seed)
    in_win = [r for r in by_sent if t0 <= r.t_sent < t1]
    keep = min(1.0, PARTICLES_PER_S * n / max(1, len(in_win)))
    particles = []
    for r in in_win:
        if rng.random() < keep:
            warm = r.cached_tokens >= 0.5 * r.prompt_tokens
            particles.append([int((r.t_sent - t0) * 1000), REGIONS.index(r.region), idx[r.backend], 0 if warm else 1,
                              round(r.ttft_s, 2)])
    window = [r for r in records if t0 <= r.t_sent < t1]
    summary = summarise(window, SLO)
    busy_total = sum(map(sum, busy))
    summary["rebuild_share_of_gpu_time"] = sum(map(sum, rebuild)) / busy_total if busy_total else 0
    summary["utilisation"] = busy_total / (slots * len(names) * n)
    summary["requests_per_s"] = len(window) / n
    return {"util": util, "rebuild": reb, "series": series, "particles": particles,
            "summary": {k: round(v, 4) for k, v in summary.items()}}


def capacity(cl, policy, rates, seeds=(31, 32)):
    """Highest rate before a backlog forms: p95 wait for a free GPU slot under 0.5 s."""
    best = 0.0
    for rate in rates:
        q = statistics.fmean(summarise(simulate(generate("mixed", rate, 180, seed=s), policy, cl).records)["queue_p95_s"]
                             for s in seeds)
        if q <= 0.5:
            best = rate
        else:
            break
    return best


def build() -> dict:
    cl, spec = cluster()
    names = [b.name for b in cl.backends]
    sessions = generate("mixed", RATE, DURATION, seed=21)
    typical = simulate(sessions, BASELINE, cl).records
    ours = simulate(sessions, "humboldt", cl).records
    pt = Path("results/pressure_test.json")
    if pt.exists():   # finer grid and more seeds, from bench.pressure_test
        d = json.loads(pt.read_text())
        cap = {"typical": d["capacity"][BASELINE], "humboldt": d["capacity"]["humboldt"],
               "cache_aware_local": d["capacity"]["cache_aware_local"]}
        robust = {p: {k: d["headline"][p][k]["mean"] for k in ("ttft_p95_s", "ttft_p99_s", "slo_attainment", "cache_hit_rate")}
                  for p in (BASELINE, "cache_aware_local", "humboldt")}
        uneven = {p: d["sensitivity"]["callers_london_heavy"][p]["ttft_p99_s"] for p in ("cache_aware_local", "humboldt")}
    else:
        rates = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
        cap = {"typical": capacity(cl, BASELINE, rates), "humboldt": capacity(cl, "humboldt", rates)}
        robust, uneven = None, None
    return {
        "meta": {"gpus": len(names), "sites": SITES, "regions": REGIONS, "names": names,
                 "gpu": "H100 80GB", "model": "Llama 3.1 8B Instruct", "engine": "vLLM with prefix caching on every GPU",
                 "rate_sessions_per_s": RATE, "window_s": WINDOW, "slo_s": SLO, "baseline": BASELINE,
                 "mix": "45% multi-turn chat, 25% agent loops, 20% RAG over shared documents, 10% one-off questions",
                 "spec": spec},
        "capacity_sessions_per_s": cap,
        "robust": robust,             # means over five traffic samples
        "uneven_callers_p99": uneven,  # 70% of callers in London
        "typical": side(typical, names, spec, 1),
        "humboldt": side(ours, names, spec, 2),
    }


def main():
    data = build()
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    t, h = data["typical"]["summary"], data["humboldt"]["summary"]
    print(f"typical : p95 {t['ttft_p95_s']:.2f}s rebuilt {1 - t['cache_hit_rate']:.0%} within SLO {t['slo_attainment']:.0%} util {t['utilisation']:.0%}")
    print(f"humboldt: p95 {h['ttft_p95_s']:.2f}s rebuilt {1 - h['cache_hit_rate']:.0%} within SLO {h['slo_attainment']:.0%} util {h['utilisation']:.0%}")
    print(f"capacity: {data['capacity_sessions_per_s']}")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
