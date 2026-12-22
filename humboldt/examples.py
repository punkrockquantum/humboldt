"""The example library: many situations, each simulated on real traffic with every router.

    python -m humboldt.examples build            # run them all (about 30 minutes on 2 cores)
    python -m humboldt.examples run agents.two-large.uneven.50   # re-run one and compare with the published figures

One case is a traffic type, a fleet layout, a pattern of demand and a load level. Every router gets
exactly the same requests on the same simulated GPUs (humboldt.fleetsim, fitted to NVIDIA's published
H100 throughput). Each case is run on two separate stretches of the trace; the console shows the
average, and both stretches must agree before a case is called a win. Nothing here is tuned per case.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from .engine import EngineParams
from .fleetsim import Fleet, simulate, summarise
from .stats import pct
from .traces import copilot, mooncake

LIBRARY = Path(__file__).parent / "ui" / "examples.json"

ROUTERS = {"typical": "geo_least_loaded", "llmd": "llmd", "humboldt": "humboldt"}
EVEN = {"london": 0.40, "frankfurt": 0.25, "virginia": 0.35}
UNEVEN = {"london": 0.70, "frankfurt": 0.20, "virginia": 0.10}
EU_SITES = {"london", "frankfurt"}

COPILOT_WINDOW_S = 900
MOONCAKE_SPAN_S = 3536          # the Mooncake traces cover just under an hour

TRAFFIC = {
    "agents": {"label": "Coding agents", "note": "GitHub Copilot agent sessions, June 2026: long prompts, many calls per task"},
    "chat": {"label": "Chat", "note": "Kimi conversations, Mooncake trace: little context shared between requests"},
    "tools": {"label": "Tool-using assistant", "note": "Kimi tool calls, Mooncake trace: some shared context, sent in bursts"},
}
LAYOUTS = {
    "one-site": {"label": "One site, 4 GPUs", "sites": {"london": 4}},
    "two-small": {"label": "Two sites, 4 GPUs", "sites": {"london": 2, "virginia": 2}},
    "two-large": {"label": "Two sites, 8 GPUs", "sites": {"london": 4, "virginia": 4}},
    "three": {"label": "Three sites, 8 GPUs", "sites": {"london": 3, "frankfurt": 2, "virginia": 3}},
}
DEMAND = {
    "even": {"label": "Spread out", "shares": EVEN},
    "uneven": {"label": "Mostly one region", "shares": UNEVEN},
    "uneven-eu": {"label": "Mostly one region, EU data stays in the EU", "shares": UNEVEN},
}
LOADS = {20: "Quiet", 35: "Normal", 50: "Busy", 65: "Very busy", 80: "Near the limit"}
MEMORY = {"cpu_cache_tokens": 4_000_000, "site_cache_tokens": 100_000_000}   # LMCache-style, per GPU and per site
QUANTILES = (10, 25, 50, 75, 90, 95, 97.5, 99, 99.5)
LEVEL = 0.05                    # differences under 5% are called level


def engine() -> EngineParams:
    return EngineParams.h100_llama8b_calibrated()


def sessions(trace: str, window: int, shares: dict, load: float, max_prompt: int | None = None):
    """window 0 or 1: two non-overlapping slices of a trace. Load is the share of Copilot
    sessions, or the speed-up of a Mooncake trace. max_prompt leaves out Copilot calls longer than a real
    model accepts."""
    if trace == "copilot":
        lo, hi = window * COPILOT_WINDOW_S, (window + 1) * COPILOT_WINDOW_S
        out = [s for s in copilot(shares=shares, sample=load, max_prompt=max_prompt) if lo <= s.start_s < hi]
        for s in out:
            s.start_s -= lo
        return out
    half = MOONCAKE_SPAN_S / 2
    return mooncake(trace, shares=shares, start_s=window * half, duration_s=half, speed=load)


def cases() -> list[str]:
    """Every case id: traffic.layout.demand.load, with .mem when engines also keep context in memory tiers."""
    out = []
    for t in TRAFFIC:
        for lay in LAYOUTS:
            for d in (["even"] if lay == "one-site" else DEMAND):    # one site: where callers are changes nothing
                for ld in LOADS:
                    out.append(f"{t}.{lay}.{d}.{ld}")
                    if lay == "two-large":
                        out.append(f"{t}.{lay}.{d}.{ld}.mem")
    return out


def _case_sessions(case: str, window: int):
    t, lay, d, ld = case.split(".")[:4]
    gpus = sum(LAYOUTS[lay]["sites"].values())
    load = int(ld) / 100 * gpus / 8                 # same traffic per GPU whatever the fleet size
    shares = DEMAND[d]["shares"]
    if t == "agents":
        return sessions("copilot", window, shares, load)
    return sessions({"chat": "conversation_trace", "tools": "toolagent_trace"}[t], window, shares,
                    load * {"chat": 10, "tools": 5}[t])


def _fleet(case: str) -> Fleet:
    parts = case.split(".")
    sites = LAYOUTS[parts[1]]["sites"]
    extra = dict(MEMORY) if "mem" in parts else {}
    if parts[2] == "uneven-eu":
        eu = {s for s in sites if s in EU_SITES}
        extra["allowed_sites"] = {"london": eu, "frankfurt": eu, "virginia": set(sites)}
    return Fleet(sites, engine=engine(), **extra)


def run_one(job: tuple) -> tuple:
    case, window, router = job
    res = simulate(_case_sessions(case, window), ROUTERS[router], _fleet(case))
    m, ttft = summarise(res), [r[5] for r in res.records]
    per: dict = {}
    for r in res.records:
        per[r[2]] = per.get(r[2], 0) + 1
    return job, {"p50": m["ttft_p50_s"], "p95": m["ttft_p95_s"], "p99": m["ttft_p99_s"],
                 "conversation": m["model_s_per_conversation"], "reuse": m["reuse"],
                 "under2": sum(1 for x in ttft if x <= 2.0) / len(ttft), "moved": m["cross_site_share"],
                 "q": [pct(ttft, q) for q in QUANTILES], "requests": len(ttft),
                 "gpus": {k: per[k] / len(ttft) for k in sorted(per)}}


def combine(runs: list[dict]) -> dict:
    """Average the two stretches; keep each one's p99 and conversation time, so agreement can be checked."""
    mean = lambda k: statistics.fmean(r[k] for r in runs)
    out = {k: round(mean(k), 4) for k in ("p50", "p95", "p99", "conversation", "reuse", "under2", "moved")}
    out["q"] = [round(statistics.fmean(v), 3) for v in zip(*(r["q"] for r in runs))]
    out["requests"] = sum(r["requests"] for r in runs)
    names = sorted({g for r in runs for g in r["gpus"]})
    out["gpus"] = {g: round(statistics.fmean(r["gpus"].get(g, 0) for r in runs), 3) for g in names}
    out["runs"] = [{"p99": round(r["p99"], 4), "conversation": round(r["conversation"], 3)} for r in runs]
    return out


def verdict(case: dict, against: str, metric: str = "p99") -> str:
    """ahead / behind only if the average differs by 5% or more and both stretches agree on direction."""
    h, o = case["humboldt"], case[against]
    change = h[metric] / o[metric] - 1
    each = [a[metric] / b[metric] - 1 for a, b in zip(h["runs"], o["runs"])]
    if change <= -LEVEL and all(x < 0 for x in each):
        return "ahead"
    if change >= LEVEL and all(x > 0 for x in each):
        return "behind"
    return "level"


def run_case(case: str) -> dict:
    if case not in cases():
        raise ValueError(f"No example called {case}")
    return {r: combine([run_one((case, w, r))[1] for w in (0, 1)]) for r in ROUTERS}


def library() -> dict:
    return json.loads(LIBRARY.read_text())


def compare(case: str) -> dict:
    """Re-run a case here and now, and compare it with the published figures."""
    t0 = time.time()
    got, want = run_case(case), library()["cases"][case]
    worst = max(abs(got[r][k] - want[r][k]) for r in ROUTERS for k in ("p50", "p95", "p99", "conversation", "reuse"))
    return {"case": case, "result": got, "matches": worst < 1e-3, "largest_difference": worst, "seconds": round(time.time() - t0, 1)}


def build(raw: Path) -> None:
    """Run every case; resumes from `raw` if interrupted."""
    from multiprocessing import Pool
    done = {}
    if raw.exists():
        done = {tuple(j): m for j, m in map(json.loads, raw.read_text().splitlines())}
    todo = [(c, w, r) for c in cases() for w in (0, 1) for r in ROUTERS if (c, w, r) not in done]
    with Pool() as pool, raw.open("a") as fh:
        for n, (job, m) in enumerate(pool.imap_unordered(run_one, todo), 1):
            done[job] = m
            fh.write(json.dumps([job, m]) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"{n} of {len(todo)}", flush=True)
    out = {c: {r: combine([done[(c, w, r)] for w in (0, 1)]) for r in ROUTERS} for c in cases()}
    LIBRARY.write_text(json.dumps({
        "traffic": TRAFFIC, "layouts": LAYOUTS, "demand": {k: {"label": v["label"], "shares": v["shares"]} for k, v in DEMAND.items()},
        "loads": LOADS, "quantiles": QUANTILES, "level": LEVEL, "cases": out}, separators=(",", ":")))
    print(f"wrote {LIBRARY} ({LIBRARY.stat().st_size // 1024} KB, {len(out)} cases, {len(done)} simulations)")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["build"]:
        build(Path(argv[1] if len(argv) > 1 else "results/examples_raw.jsonl"))
        return 0
    if argv[:1] == ["run"] and len(argv) == 2:
        r = compare(argv[1])
        print(json.dumps(r))
        return 0 if r["matches"] else 1
    if argv == ["list"]:
        print("\n".join(cases()))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
