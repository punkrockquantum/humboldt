"""Fit the GPU engine model to NVIDIA's published H100 throughput for Llama 3.1 8B (FP8, TP1).

Source: TensorRT-LLM performance overview (v0.17 data), "H100 80GB HBM3", FP8,
https://nvidia.github.io/TensorRT-LLM/0.19.0rc0/performance/perf-overview.html

    python scripts/calibrate_engine.py     # writes results/calibration.json
"""
import itertools
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from humboldt.engine import EngineParams, throughput

PUBLISHED = {(128, 128): 28836.77, (128, 2048): 21109.38, (128, 4096): 13593.65, (500, 2000): 16500.69,
             (1000, 1000): 15244.78, (2048, 128): 3556.73, (2048, 2048): 9488.42, (5000, 500): 3559.36,
             (20000, 2000): 1401.31}


def error(p):
    errs = [math.log(throughput(p, i, o, n=800 if o < 1000 else 400) / v) for (i, o), v in PUBLISHED.items()]
    return sum(abs(e) for e in errs) / len(errs), errs


def main():
    base = EngineParams.h100_llama8b_fp8()
    best = (error(base)[0], base)
    grid = {"base_ms": [2.4, 2.8, 3.2, 3.6], "per_seq_ms": [0.004, 0.007, 0.010],
            "kv_ms_per_1k": [0.012, 0.016, 0.020, 0.025], "prefill_ms_per_token": [0.010, 0.012, 0.014, 0.0165],
            "max_seqs": [256, 512]}
    for combo in itertools.product(*grid.values()):
        p = replace(base, **dict(zip(grid.keys(), combo)))
        e = error(p)[0]
        if e < best[0]:
            best = (e, p)
    e, p = best
    _, errs = error(p)
    rows = [{"isl": i, "osl": o, "published": v, "model": round(v * math.exp(x)), "error_pct": round((math.exp(x) - 1) * 100, 1)}
            for ((i, o), v), x in zip(PUBLISHED.items(), errs)]
    out = {"fitted_fp8": asdict(p), "mean_abs_error_pct": round((math.exp(e) - 1) * 100, 1), "points": rows,
           "source": "NVIDIA TensorRT-LLM performance overview, H100 80GB HBM3, Llama 3.1 8B FP8 TP1"}
    Path("results").mkdir(exist_ok=True)
    Path("results/calibration.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"ISL {r['isl']:5} OSL {r['osl']:4}: published {r['published']:8.0f}  model {r['model']:8.0f}  ({r['error_pct']:+.0f}%)")
    print("fitted:", asdict(p), "mean abs error", out["mean_abs_error_pct"], "%")


if __name__ == "__main__":
    main()
