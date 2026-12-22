"""Check every published figure against the result files. Fails if any has drifted.

    python scripts/check_claims.py            # a second or two
    python scripts/check_claims.py --rerun    # also re-simulates a sample from scratch (about a minute)

Each claim is the exact wording used in the README or the evidence, rebuilt here from results/*.json. If a
result changes, the rebuilt sentence no longer matches the text and the check fails.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
load = lambda p: json.loads((ROOT / p).read_text())
load_lines = lambda p: (ROOT / p).read_text().splitlines()
README, EVIDENCE = (ROOT / "README.md").read_text(), (ROOT / "results/EVIDENCE.md").read_text()
R = ("typical", "llmd", "humboldt")


def claims():
    """Yields (where, text that must appear there)."""
    E, H, L, LT, C = load("results/real_eval.json"), load("results/holdout.json"), load("results/live_copilot.json"), load("results/load_test.json"), load("results/calibration.json")
    S, cap = E["scenarios"], E["capacity"]
    pair = lambda m: f"{m['ttft_p95_s']:.2f} / {m['ttft_p99_s']:.2f}"
    drop = lambda k, against, m="ttft_p99_s": round(100 * (1 - S[k]["humboldt"][m] / S[k][against][m]))

    for name, k in (("Copilot agents, balanced callers", "agents_balanced"), ("Copilot agents, 70% of callers in London", "agents_uneven"),
                    ("Same, EU callers kept in EU sites", "agents_uneven_eu_residency"), ("Mooncake chat, balanced", "chat_balanced"),
                    ("Mooncake chat, uneven", "chat_uneven"), ("Mooncake tools, balanced", "tools_balanced"), ("Mooncake tools, uneven", "tools_uneven"),
                    ("Copilot agents, balanced (p95 / p99)", "agents_balanced_tiers"), ("Copilot agents, uneven", "agents_uneven_tiers"),
                    ("Mooncake chat, balanced", "chat_balanced_tiers")):
        yield "evidence", f"| {name} | {pair(S[k]['typical'])} | {pair(S[k]['llmd'])} | **{pair(S[k]['humboldt'])}** |"
    for name, k in (("Copilot agents, balanced callers", "agents_balanced"), ("Copilot agents, 70% of callers in London", "agents_uneven"),
                    ("Same, EU callers kept in EU sites", "agents_uneven_eu_residency"), ("Copilot agents, balanced, with memory tiers", "agents_balanced_tiers"),
                    ("Copilot agents, uneven, with memory tiers", "agents_uneven_tiers")):
        v = [S[k][r]["model_s_per_conversation"] for r in R]
        yield "evidence", f"| {name} | " + " | ".join(f"**{x:.1f}**" if x == min(v) else f"{x:.1f}" for x in v) + " |"
    for name, k in (("Copilot agents, callers spread evenly", "agents_balanced"), ("Copilot agents, 70% of callers in one region", "agents_uneven"),
                    ("Same, with EU callers kept in EU sites", "agents_uneven_eu_residency"), ("Mooncake chat (little shared context)", "chat_balanced")):
        t, l, h = (S[k][r]["ttft_p99_s"] for r in R)
        yield "readme", f"| {name} | {t:.2f} s | {l:.2f} s | **{h:.2f} s** |"

    reuse = {r: round(100 * S["agents_balanced"][r]["reuse"]) for r in R}
    yield "evidence", f"typical {reuse['typical']}%, llm-d {reuse['llmd']}%, Humboldt {reuse['humboldt']}%"
    c = {r: {t: round(100 * cap[r][f"max_load_p99_under_{t}s"]) for t in ("2.5", "3.0")} for r in R}
    for t in ("2.5", "3.0"):
        yield "evidence", f"| {t} s | {c['typical'][t]}% | {c['llmd'][t]}% | **{c['humboldt'][t]}%** |"
    yield "readme", f"8 GPUs carry {c['typical']['3.0']}% (typical), {c['llmd']['3.0']}% (llm-d) and {c['humboldt']['3.0']}% (Humboldt) of the Copilot peak hour with p99 under 3 s"
    at = lambda ld: [cap[r][ld]["ttft_p99_s"] for r in R]
    yield "evidence", "At 70%, p99 is {:.1f} s with typical routing, {:.1f} s with llm-d and {:.1f} s with Humboldt.".format(*at("0.7"))
    yield "evidence", "At 80% it is {:.1f} s, {:.1f} s and {:.1f} s.".format(*at("0.8"))
    fewer = {r: round(100 * (1 - c[r]["3.0"] / c["humboldt"]["3.0"])) for r in ("typical", "llmd")}
    yield "evidence", f"about {fewer['llmd']}% fewer GPUs than llm-d and about {fewer['typical']}% fewer than typical routing"
    yield "evidence", f"about ${1000 * 2.5 * 8760 * (1 - c['llmd']['3.0'] / c['humboldt']['3.0']) / 1e6:.1f}M a year against llm-d"

    agents = ("agents_balanced", "agents_uneven", "agents_uneven_eu_residency", "agents_balanced_tiers", "agents_uneven_tiers")
    against = [drop(k, "typical") for k in agents]
    yield "evidence", f"p99 {min(against)}% to {max(against)}% lower, and roughly {round(100 * (c['humboldt']['3.0'] / c['typical']['3.0'] - 1))}% more capacity at a 3 s target"
    mc = "model_s_per_conversation"
    yield "evidence", f"p99 {drop('agents_balanced', 'llmd')}% lower, model time per conversation {drop('agents_balanced', 'llmd', mc)}% lower"
    yield "evidence", f"p99 is {drop('agents_uneven', 'llmd')}% lower than llm-d and conversations take {drop('agents_uneven', 'llmd', mc)}% less model time"
    yield "evidence", f"falls to {drop('agents_uneven_eu_residency', 'llmd')}% and {drop('agents_uneven_eu_residency', 'llmd', mc)}%"
    moon = [drop(k, "typical") for k in ("chat_balanced", "chat_uneven", "tools_balanced", "tools_uneven")]
    yield "evidence", f"p99 {min(moon)}% to {max(moon)}% lower than typical routing"
    dearest = max((v["humboldt"]["egress_usd_per_million_requests"], v["humboldt"]["cross_site_share"]) for v in S.values())
    yield "evidence", f"at most ${dearest[0]:.2f} per million requests (Copilot, uneven callers, {round(100 * dearest[1])}% of requests moved)"

    names = {"typical": "Typical", "llmd": "llm-d", "humboldt_before": "Humboldt before this change"}
    for d in ("even", "uneven"):
        for r, n in names.items():
            x = H[d]["humboldt_against"][r]
            yield "evidence", (f"| {d} | {n} | {H[d][r][mc]:.1f} s | {pair(H[d][r])} | "
                               f"{-100 * x['change']:.0f}% lower ({-100 * x['ci95'][1]:.0f}% to {-100 * x['ci95'][0]:.0f}%) |")
        yield "evidence", f"| {d} | Humboldt | {H[d]['humboldt'][mc]:.1f} s | {pair(H[d]['humboldt'])} |"
    e, a = H["even"]["humboldt"], H["even"]["humboldt_against"]
    yield "evidence", f"replays {e['conversations']} Copilot sessions ({e['calls']:,} calls"
    yield "readme", (f"on {e['conversations']} Copilot sessions kept out of all tuning, total model time per conversation was {-100 * a['llmd']['change']:.0f}% lower than llm-d "
                     f"(95% range {-100 * a['llmd']['ci95'][1]:.0f}% to {-100 * a['llmd']['ci95'][0]:.0f}%) and {-100 * a['typical']['change']:.0f}% lower than typical routing")

    span = lambda v: f"{v[0]:.2f}" if len(v) == 1 else f"{min(v):.2f} to {max(v):.2f}"
    for ld, by in L["runs"].items():
        for r, n in (("typical", "Nearest site, least loaded"), ("llmd", "llm-d"), ("humboldt", "Humboldt")):
            yield "evidence", f"| {round(100 * float(ld))}% | {n} | {len(by[r])} | {span([x['ttft_p95_s'] for x in by[r]])} | {span([x['ttft_p99_s'] for x in by[r]])} |"
        assert max(x["ttft_p95_s"] for x in by["humboldt"]) < min(x["ttft_p95_s"] for x in by["llmd"]), "live: Humboldt ahead of llm-d in every run"
        assert all(x["errors"] == 0 for v in by.values() for x in v), "live: no errors in any run"

    sys.path.insert(0, str(ROOT))
    from humboldt.examples import verdict
    cases = load("humboldt/ui/examples.json")["cases"]
    n = len(cases)
    behind = set()
    for against, label in (("typical", "Typical routing"), ("llmd", "llm-d")):
        for metric, name in (("p99", "p99 first token"), ("conversation", "Total model time")):
            v = {k: verdict(c, against, metric) for k, c in cases.items()}
            behind |= {k for k, x in v.items() if x == "behind"}
            row = [sum(x == w for x in v.values()) for w in ("ahead", "level", "behind")]
            yield "evidence", "| {} | {} | {} | {} | {} |".format(label, name, *row)
            if metric == "p99":
                yield "readme", "| {} | {} | {} | {} |".format(label, *row)
    chat = {k for k in behind if k.startswith("chat.two-") and ".uneven-eu." in k and int(k.split(".")[3]) >= 50}
    assert behind - chat == {"agents.one-site.even.20", "agents.one-site.even.80"}, "the description of where Humboldt is behind"
    yield "evidence", f"({len(load_lines('results/examples_raw.jsonl')):,} simulations)"
    yield "readme", f"Across {n} examples"
    yield "readme", f"holds {n} worked examples"
    yield "readme", f"**Examples:** {n} situations"
    yield "evidence", f"the {n} examples in the console"
    yield "evidence", f"{C['mean_abs_error_pct']:.0f}% mean error over {len(C['points'])} published points"
    ok = [x for x in LT["results"] if x["errors"] == 0]
    yield "evidence", (f"median {max(x['router_overhead_p50_ms'] for x in ok):.1f} ms and p99 {max(x['router_overhead_p99_ms'] for x in ok):.1f} ms added per request "
                       f"up to about {round(max(x['achieved_rps'] for x in ok), -1):.0f} requests a second")


def main() -> int:
    bad, n = [], 0
    for where, text in claims():
        n += 1
        if text not in (README if where == "readme" else EVIDENCE):
            bad.append(f"{where}: results now say\n    {text}\n  and the text does not")
    if load("results/real_eval.json")["policy_sha1"] != hashlib.sha1((ROOT / "humboldt/policy.py").read_bytes()).hexdigest():
        bad.append("humboldt/policy.py has changed since the evaluation was run: re-run python -m bench.real_eval")
    n += 1
    if "--rerun" in sys.argv:
        sys.path.insert(0, str(ROOT))
        from bench import real_eval as RE
        from humboldt import examples as EX
        done = {json.dumps(j, sort_keys=True): m for j, m in map(json.loads, (ROOT / "results/real_eval_raw.jsonl").read_text().splitlines())}
        for name, router in (("agents_uneven", "humboldt"), ("agents_balanced", "llmd"), ("chat_balanced", "typical"), ("tools_uneven", "humboldt")):
            tr, ld, sh, ex = RE.SCENARIOS[name]
            job = (name, tr, 1, sh, ld, router, ex)
            got, want = RE.run(job)[1], done[json.dumps(json.loads(json.dumps(RE._key(job), default=str)), sort_keys=True)]
            n += 1
            if abs(got["ttft_p99_s"] - want["ttft_p99_s"]) > 1e-9:
                bad.append(f"re-running {name} with {router} gave p99 {got['ttft_p99_s']}, not {want['ttft_p99_s']}")
        for case in ("agents.two-small.uneven.50", "chat.two-large.even.80", "tools.three.uneven-eu.35", "agents.two-large.even.35.mem"):
            n += 1
            if not (r := EX.compare(case))["matches"]:
                bad.append(f"re-running {case} differs by {r['largest_difference']}")
    print("\n".join(bad) if bad else f"All {n} checks pass.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
