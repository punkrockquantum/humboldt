"""Whole-conversation test on Copilot sessions used in no tuning run and no other evaluation.

    python -m bench.holdout        # -> results/holdout.json

bench.real_eval and all tuning sample sessions by a fixed hash below 0.7 (its capacity sweep above
70% load is the one exception, run after the settings were fixed). This takes the other 30%, over
all four quarters of the peak hour, on 4 H100s. The simulation is closed loop: each call
is sent only when the one before has finished plus the recorded gap, so a faster answer really does
bring the next call forward. Reports total model time per conversation (waiting plus generating;
tool and thinking gaps excluded) and pairs each conversation with itself under the other router.
"""
import hashlib
import json
import random
from multiprocessing import Pool
from pathlib import Path

from bench.real_eval import BALANCED, UNEVEN, WINDOW, params
from humboldt.fleetsim import Fleet, simulate
from humboldt.stats import pct
from humboldt.traces import copilot

ROUTERS = {"typical": ("geo_least_loaded", None), "llmd": ("llmd", None),
           "humboldt_before": ("humboldt", {"delay_weight": 0.0, "cold_spread_s": 0.0}), "humboldt": ("humboldt", None)}


def sessions(w, shares):
    u = lambda sid: int(hashlib.blake2b(sid[2:].encode(), digest_size=4).hexdigest(), 16) / 2 ** 32
    out = [s for s in copilot(shares=shares) if u(s.sid) >= 0.7 and w * WINDOW <= s.start_s < (w + 1) * WINDOW]
    for s in out:
        s.start_s -= w * WINDOW
    return out


def run(job):
    demand, w, r = job
    policy, kw = ROUTERS[r]
    res = simulate(sessions(w, BALANCED if demand == "even" else UNEVEN), policy,
                   Fleet({"london": 2, "virginia": 2}, engine=params()), policy_kwargs=kw)
    per: dict = {}
    for x in res.records:
        per[f"{w}:{x[13]}"] = per.get(f"{w}:{x[13]}", 0.0) + x[6]
    return job, per, [x[5] for x in res.records]


def paired(a, b, n=1000):
    """Change in total model time, b against a, with a 95% range from resampling conversations."""
    ks, rng = sorted(a), random.Random(1)
    f = lambda s: sum(b[k] for k in s) / sum(a[k] for k in s) - 1
    sims = sorted(f([rng.choice(ks) for _ in ks]) for _ in range(n))
    return {"change": f(ks), "ci95": [sims[int(.025 * n)], sims[int(.975 * n)]]}


def main():
    jobs = [(d, w, r) for d in ("even", "uneven") for w in range(4) for r in ROUTERS]
    per, ttft = {}, {}
    with Pool() as p:
        for (d, w, r), c, t in p.imap(run, jobs):
            per.setdefault((d, r), {}).update(c)
            ttft.setdefault((d, r), []).extend(t)
    out = {}
    for d in ("even", "uneven"):
        out[d] = {r: {"conversations": len(per[d, r]), "calls": len(ttft[d, r]),
                      "model_s_per_conversation": sum(per[d, r].values()) / len(per[d, r]),
                      "ttft_p95_s": pct(ttft[d, r], 95), "ttft_p99_s": pct(ttft[d, r], 99)} for r in ROUTERS}
        out[d]["humboldt_against"] = {r: paired(per[d, r], per[d, "humboldt"]) for r in ROUTERS if r != "humboldt"}
    Path("results/holdout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
