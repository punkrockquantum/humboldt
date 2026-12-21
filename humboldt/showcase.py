"""Data for the console's opening comparison: a replay of real traffic on the calibrated fleet model.

    python -m humboldt.showcase          # needs data/ from scripts/fetch_traces.py; writes humboldt/ui/showcase.json

Traffic: the busiest hour of GitHub Copilot's published coding-agent trace (1 June
2026, 11:00-12:00 UTC; Azure Public Dataset, CC-BY 4.0): real sessions, real
prompt and reply sizes, real timing. Fleet: 8 H100s (4 London, 4 Virginia), as in the evaluation, on the
GPU model calibrated to NVIDIA's published numbers. Caller regions are assigned
by stated shares, because the trace does not say where callers are.

Both sides get exactly the same sessions. Headline figures come from
results/real_eval.json (frozen router, real traces), not from this replay.
"""
from __future__ import annotations

import json
import random
from bisect import bisect_left
from pathlib import Path

from .engine import EngineParams
from .fleetsim import Fleet, simulate, summarise
from .sim import pct
from .traces import copilot

SITES = {"london": 4, "virginia": 4}
REGIONS = ["london", "frankfurt", "virginia"]
SHARES = {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
WINDOW = (1440, 1560)        # two minutes replayed, once the hour's traffic has built up
SLO = 2.0
BASELINE = "geo_least_loaded"
SAMPLE = 0.45                 # share of the hour's sessions replayed, a busy load for 8 GPUs
PARTICLES_PER_S = 30
OUT = Path(__file__).parent / "ui" / "showcase.json"


def digit(x: float) -> str:
    return str(max(0, min(9, int(round(x * 9)))))


def side(res, names, seed, max_running):
    t0, t1 = WINDOW
    n = t1 - t0
    idx = {nm: i for i, nm in enumerate(names)}
    running = [[0.0] * len(names) for _ in range(n)]
    rebuilt = [[0.0] * len(names) for _ in range(n)]
    prompt = [[0.0] * len(names) for _ in range(n)]
    for r in res.records:
        gi = idx[r[2]]
        start, first, done = r[10], r[11], r[12]
        a, b = max(start, t0), min(done, t1)
        s = int(a)
        while s < b:
            e = min(b, s + 1)
            running[s - t0][gi] += e - max(a, s)
            s += 1
        if t0 <= start < t1:
            k = int(start) - t0
            prompt[k][gi] += r[3]
            rebuilt[k][gi] += r[3] - r[4]
    util = ["".join(digit(running[s][g] / max_running) for g in range(len(names))) for s in range(n)]
    reb = ["".join(digit(rebuilt[s][g] / prompt[s][g] if prompt[s][g] else 0) for g in range(len(names))) for s in range(n)]
    recs = sorted(res.records, key=lambda r: r[9])
    sent = [r[9] for r in recs]
    starts = sorted(r[10] for r in recs)
    arrivals = sorted(r[10] - r[7] for r in recs)
    series = []
    for s in range(n):
        t = t0 + s + 1
        win = recs[bisect_left(sent, t - 10):bisect_left(sent, t)]
        tt = [r[5] for r in win]
        ptoks = sum(r[3] for r in win) or 1
        waiting = bisect_left(arrivals, t) - bisect_left(starts, t)
        series.append({"p95": round(pct(tt, 95), 2) if tt else None, "p99": round(pct(tt, 99), 2) if tt else None,
                       "rebuilt": round(1 - sum(r[4] for r in win) / ptoks, 3),
                       "slo": round(sum(1 for x in tt if x <= SLO) / len(tt), 3) if tt else None,
                       "rps": round(len(win) / 10, 1), "waiting": max(0, waiting)})
    rng = random.Random(seed)
    in_win = [r for r in recs if t0 <= r[9] < t1]
    keep = min(1.0, PARTICLES_PER_S * n / max(1, len(in_win)))
    particles = [[int((r[9] - t0) * 1000), REGIONS.index(r[1]), idx[r[2]], 0 if r[4] >= 0.5 * r[3] else 1, round(r[5], 2)]
                 for r in in_win if rng.random() < keep]
    window_res = type(res)(res.policy, [r for r in res.records if t0 <= r[9] < t1])
    window_res.prefill_tokens = res.prefill_tokens
    summary = {k: round(v, 4) for k, v in summarise(window_res, SLO).items()}
    return {"util": util, "rebuild": reb, "series": series, "particles": particles, "summary": summary}


def build() -> dict:
    p = EngineParams(**json.loads(Path("results/calibration.json").read_text())["fitted_fp8"])
    fleet = Fleet(SITES, engine=p)
    names = [f"{site[:3]}-{i + 1:02d}" for site, k in SITES.items() for i in range(k)]
    sessions = [s for s in copilot(shares=SHARES, sample=SAMPLE) if s.start_s < WINDOW[1]]
    typical = simulate(sessions, BASELINE, fleet)
    ours = simulate(sessions, "humboldt", fleet)
    max_running = max(1.0, p.max_seqs * 0.25)
    ev = json.loads(Path("results/real_eval.json").read_text()) if Path("results/real_eval.json").exists() else None
    return {
        "meta": {"gpus": len(names), "sites": SITES, "regions": REGIONS, "names": names, "gpu": "H100 80GB",
                 "model": "an 8B-class model in FP8", "engine": "vLLM-style continuous batching with prefix caching on every GPU",
                 "traffic": "the busiest hour of GitHub Copilot's published coding-agent trace (1 June 2026)",
                 "window_s": WINDOW, "slo_s": SLO, "baseline": BASELINE, "sample": SAMPLE,
                 "calibration": "GPU model fitted to NVIDIA's published H100 throughput (9% mean error)"},
        "typical": side(typical, names, 1, max_running),
        "humboldt": side(ours, names, 2, max_running),
        "evaluation": ev and {"scenarios": {k: {r: {m: v[r][m] for m in ("ttft_p95_s", "ttft_p99_s", "reuse", "slo_attainment",
                                                                         "admission_wait_p95_s", "cross_site_share")}
                                                for r in ("typical", "llmd", "humboldt")} for k, v in ev["scenarios"].items()},
                              "capacity": {r: {k: v for k, v in ev["capacity"][r].items() if k.startswith("max_load")} for r in ev["capacity"]},
                              "load_curve": {r: {ld: v for ld, v in ev["capacity"][r].items() if not ld.startswith("max_load")} for r in ev["capacity"]}},
    }


def main():
    data = build()
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    for k in ("typical", "humboldt"):
        s = data[k]["summary"]
        print(f"{k:9} p95 {s['ttft_p95_s']:.2f}s p99 {s['ttft_p99_s']:.2f}s reuse {s['reuse']:.0%} within SLO {s['slo_attainment']:.0%} wait95 {s['admission_wait_p95_s']:.2f}")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
