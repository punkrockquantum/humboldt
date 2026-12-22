"""Compare a real-GPU benchmark run with the simulator's prediction for the same fleet and traffic.

    python -m bench.compare_gpu_vs_sim [--config deploy/gpu_benchmark/fleet.yaml]

Reads results/gpu_<trace>.json from bench.live --trace, simulates the same trace
on a fleet with the same sites and GPU counts, and reports measured against
predicted time to first token for each router. Large gaps mean the simulator's
GPU model or assumptions need correcting before its other results are trusted.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from bench.real_eval import BALANCED, params, sessions
from humboldt.fleetsim import Fleet, simulate, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="deploy/gpu_benchmark/fleet.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    sites = dict(Counter(b["site"] for b in cfg["backends"]))
    rtt = {(r, s): ms for r, row in cfg["rtt_ms"].items() for s, ms in row.items()}
    report = {}
    for f in sorted(Path("results").glob("gpu_*.json")):
        run = json.loads(f.read_text())
        trace, load = run["config"]["trace"], run["config"]["load"]
        conf = run["config"]
        ss = [s for s in sessions(trace, conf["window"], BALANCED, load, conf.get("max_prompt")) if s.start_s < conf["duration"]]
        report[trace] = {}
        for policy, measured in run["policies"].items():
            res = simulate(ss, policy, Fleet(sites, engine=params(), rtt_ms=rtt, block_tokens=cfg.get("block_tokens", 16) * 16))
            if conf.get("stop_after"):                       # the benchmark sent nothing after this
                res.records = [r for r in res.records if r[9] < conf["stop_after"]]
            sim = summarise(res)
            row = {k: {"measured": measured.get(k), "simulated": round(sim[k], 3)} for k in ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s")}
            report[trace][policy] = row
            print(trace, policy, " ".join(f"{k}: {v['measured']:.2f} measured / {v['simulated']:.2f} simulated" for k, v in row.items()))
    Path("results/gpu_vs_sim.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
