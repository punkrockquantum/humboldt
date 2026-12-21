"""Benchmark report: baseline routing vs Humboldt, as one self-contained HTML page.

    python -m humboldt.report --sim results/sim_results.json --live results/live_results.json \
        --fleet-gpus 512 --gpu-hour 2.50 --out results/report.html
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

BASELINES = ["round_robin", "least_loaded", "geo_round_robin"]
LABEL = {"round_robin": "Round robin", "least_loaded": "Least loaded",
         "geo_round_robin": "Nearest site + round robin", "humboldt": "Humboldt"}
WL_LABEL = {"mixed": "Mixed production-like", "chat": "Multi-turn chat", "agent": "Agent loops",
            "rag": "RAG over shared docs", "single": "Single-turn, unique (control)"}

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--grid:#e4e4e0;--series-1:#257de0;--series-2:#f47230;--rule:#d6d6d0;
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Helvetica,Arial,sans-serif;
background:var(--surface-1);color:var(--text-primary);margin:0}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
--series-1:#338ced;--series-2:#e76624;--rule:#3a3a3a}}
main{max-width:980px;margin:0 auto;padding:40px 28px 80px}
h1{font-size:30px;margin:0 0 6px;letter-spacing:-.01em} h2{font-size:20px;margin:44px 0 10px}
p{margin:8px 0;max-width:72ch} .muted{color:var(--text-secondary)} small{color:var(--text-secondary)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:26px 0}
.tile{background:var(--surface-2);border-radius:10px;padding:16px 18px}
.tile b{display:block;font-size:30px;line-height:1.15;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.tile span{color:var(--text-secondary);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--rule)} th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--text-secondary)} tr.hl td{font-weight:600}
svg text{fill:var(--text-secondary);font-size:12px} svg .lbl{fill:var(--text-primary)}
.legend{display:flex;gap:18px;font-size:13px;color:var(--text-secondary);margin:4px 0}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
details{margin:8px 0} summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
ul{max-width:72ch;padding-left:20px} li{margin:4px 0}
"""


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def pct_change(new, old):
    return (new - old) / old * 100 if old else 0.0


def best_baseline(metrics: dict, key="ttft_p95_s") -> str:
    return min(BASELINES, key=lambda p: metrics[p][key])


def capacity_chart(sim: dict, slo: float) -> str:
    """Line chart: p95 TTFT vs offered load, best baseline vs Humboldt, SLO reference line."""
    cap = sim["capacity_max_rate"]
    base = max(BASELINES, key=lambda p: cap[p])
    series = [("humboldt", "var(--series-1)"), (base, "var(--series-2)")]
    W, H, L, R, T, B = 900, 320, 52, 150, 16, 40
    ymax = 6.0
    pts_all = sim["capacity_sweep"]
    xs = [p["rate"] for p in pts_all["humboldt"]]
    xmin, xmax = min(xs), max(xs)
    X = lambda x: L + (x - xmin) / (xmax - xmin) * (W - L - R)
    Y = lambda y: T + (1 - min(y, ymax) / ymax) * (H - T - B)
    g = []
    for yv in range(0, int(ymax) + 1):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="var(--grid)"/>'
                 f'<text x="{L - 8}" y="{Y(yv) + 4:.1f}" text-anchor="end">{yv}s</text>')
    for x in xs[::2]:
        g.append(f'<text x="{X(x):.1f}" y="{H - B + 18}" text-anchor="middle">{x:g}</text>')
    g.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle">New conversations per second (offered load)</text>')
    g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(slo):.1f}" y2="{Y(slo):.1f}" stroke="var(--text-secondary)" '
             f'stroke-dasharray="4 4"/><text x="{L + 6}" y="{Y(slo) - 6:.1f}">SLO: p95 TTFT ≤ {slo:g}s</text>')
    for name, col in series:
        pts = pts_all[name]
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(p['rate']):.1f},{Y(p['ttft_p95_s']):.1f}" for i, p in enumerate(pts))
        g.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        for p in pts:
            g.append(f'<circle cx="{X(p["rate"]):.1f}" cy="{Y(p["ttft_p95_s"]):.1f}" r="4" fill="{col}" '
                     f'stroke="var(--surface-1)" stroke-width="2"><title>{LABEL[name]}: {p["rate"]:g}/s → '
                     f'p95 TTFT {p["ttft_p95_s"]:.2f}s</title></circle>')
        first = pts[0]
        dy = 18 if name == "humboldt" else -10   # Humboldt sits lower: label below its line, baseline above
        g.append(f'<text class="lbl" x="{X(first["rate"]) + 4:.1f}" y="{Y(first["ttft_p95_s"]) + dy:.1f}">{LABEL[name]}</text>')
        c = cap[name]
        if c:
            g.append(f'<line x1="{X(c):.1f}" x2="{X(c):.1f}" y1="{Y(slo):.1f}" y2="{H - B}" stroke="{col}" stroke-width="1" '
                     f'stroke-dasharray="2 3"/>')
    legend = "".join(f'<span><i class="sw" style="background:{c}"></i>{LABEL[n]}</span>' for n, c in series)
    note = f'<small>Values above {ymax:g}s are drawn at the top edge; exact numbers are in the table.</small>'
    return (f'<div class="legend">{legend}<span><i class="sw" style="background:var(--text-secondary)"></i>SLO</span></div>'
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="p95 TTFT against load">{"".join(g)}</svg>{note}')


def reduction_chart(workloads: dict) -> str:
    """Horizontal bars: % reduction in p95 TTFT vs the best baseline, per workload."""
    rows = []
    for wl, m in workloads.items():
        b = best_baseline(m)
        rows.append((wl, -pct_change(m["humboldt"]["ttft_p95_s"], m[b]["ttft_p95_s"]), b,
                     m[b]["ttft_p95_s"], m["humboldt"]["ttft_p95_s"]))
    W, rowh, L, R = 900, 34, 230, 70
    H = rowh * len(rows) + 10
    X = lambda v: L + max(0.0, v) / 100 * (W - L - R)
    g = []
    for i, (wl, red, b, bv, hv) in enumerate(rows):
        y = 6 + i * rowh
        g.append(f'<text class="lbl" x="{L - 12}" y="{y + 17}" text-anchor="end">{html.escape(WL_LABEL[wl])}</text>')
        w = X(red) - L
        if w >= 1:
            g.append(f'<rect x="{L}" y="{y + 5}" width="{w:.1f}" height="16" rx="4" fill="var(--series-1)">'
                     f'<title>{WL_LABEL[wl]}: {bv:.2f}s ({LABEL[b]}) → {hv:.2f}s</title></rect>')
        else:
            g.append(f'<line x1="{L}" x2="{L}" y1="{y + 3}" y2="{y + 23}" stroke="var(--text-secondary)"/>')
        g.append(f'<text class="lbl" x="{L + max(w, 0) + 8:.1f}" y="{y + 17}">{red:.0f}%</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="p95 TTFT reduction by workload">{"".join(g)}</svg>'


def metrics_table(m: dict, title_first="Policy") -> str:
    cols = [("ttft_p50_s", "TTFT p50 (s)"), ("ttft_p95_s", "TTFT p95 (s)"), ("ttft_p99_s", "TTFT p99 (s)"),
            ("cache_hit_rate", "Prompt tokens reused"), ("slo_attainment", "Requests within SLO"),
            ("gpu_s_per_1k_req", "GPU-s / 1k req")]
    cols = [c for c in cols if c[0] in next(iter(m.values()))]
    head = "".join(f"<th>{h}</th>" for _, h in cols)
    body = []
    for p, row in m.items():
        cells = []
        for k, _ in cols:
            v = row.get(k)
            cells.append(f"<td>{f(v * 100, 0) + '%' if k in ('cache_hit_rate', 'slo_attainment') and v is not None else f(v, 2 if 'gpu' not in k else 0)}</td>")
        body.append(f'<tr class="{"hl" if p == "humboldt" else ""}"><td>{LABEL.get(p, p)}</td>{"".join(cells)}</tr>')
    return f"<table><tr><th>{title_first}</th>{head}</tr>{''.join(body)}</table>"


def build(sim: dict, live: dict | None, fleet_gpus: int, gpu_hour: float) -> str:
    cfg = sim["config"]
    slo = cfg["slo_ttft_p95_s"]
    cap = sim["capacity_max_rate"]
    base_cap_name = max(BASELINES, key=lambda p: cap[p])
    cap_gain = pct_change(cap["humboldt"], cap[base_cap_name])
    fewer_gpus = (1 - cap[base_cap_name] / cap["humboldt"]) * 100 if cap["humboldt"] else 0
    mixed = sim["workloads"]["mixed"]
    bb = best_baseline(mixed)
    p95_cut = -pct_change(mixed["humboldt"]["ttft_p95_s"], mixed[bb]["ttft_p95_s"])
    annual = fleet_gpus * gpu_hour * 8760 * fewer_gpus / 100
    overhead = None
    if live:
        overhead = live["policies"].get("humboldt", {}).get("router_overhead_p50_ms")

    tiles = [
        (f"+{cap_gain:.0f}%", f"conversations served within the {slo:g}s p95 SLO, same GPUs"),
        (f"−{p95_cut:.0f}%", f"p95 time to first token, mixed traffic at {cfg['rate_sessions_per_s']:.1f} sessions/s"),
        (f"{mixed['humboldt']['cache_hit_rate'] * 100:.0f}%", f"prompt tokens reused from KV cache (vs {mixed[bb]['cache_hit_rate'] * 100:.0f}%)"),
    ]
    if overhead is not None:
        tiles.append((f"{overhead:.1f} ms", "median routing overhead added by Humboldt (live test)"))
    tiles_html = "".join(f'<div class="tile"><b>{v}</b><span>{html.escape(t)}</span></div>' for v, t in tiles)

    sp = sim["spillover"]
    live_html = ""
    if live:
        lp = live["policies"]
        lbb = min((p for p in BASELINES if p in lp), key=lambda p: lp[p]["ttft_p95_s"])
        lcut = -pct_change(lp["humboldt"]["ttft_p95_s"], lp[lbb]["ttft_p95_s"])
        live_html = f"""
<h2>2. Live end-to-end test</h2>
<p>The same routing code, running as the real gateway, in front of four OpenAI-compatible inference servers
(mock vLLM servers using the simulator's timing model, with emulated network distance). The client replayed
{live['sessions']} conversations through each policy and measured time to first token at the client.</p>
<p>Result: p95 TTFT fell {lcut:.0f}% against the best baseline ({LABEL[lbb]}), and the router added a median of
{f(lp['humboldt'].get('router_overhead_p50_ms'), 2)} ms (p99 {f(lp['humboldt'].get('router_overhead_p99_ms'), 2)} ms).</p>
{metrics_table({p: v for p, v in lp.items()})}
<small>Live timings include Python client overhead scaled up by the demo's time-compression, so absolute p50 values
read slightly higher than the simulation. The comparison between policies is like for like.</small>"""

    backends = cfg["backends"]
    b0 = backends[0]
    wl_tables = "".join(f"<details><summary>{html.escape(WL_LABEL[wl])}: all policies</summary>{metrics_table(m)}</details>"
                        for wl, m in sim["workloads"].items())
    sweep_rows = "".join(
        f"<tr><td>{pt['rate']:g}</td>" + "".join(
            f"<td>{sim['capacity_sweep'][p][i]['ttft_p95_s']:.2f}</td>" for p in BASELINES + ['humboldt']) + "</tr>"
        for i, pt in enumerate(sim["capacity_sweep"]["humboldt"]))
    generated = datetime.fromtimestamp(sim["generated_unix"], timezone.utc).strftime("%d %b %Y")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Humboldt benchmark report</title>
<style>{CSS}</style></head><body class="viz-root"><main>
<p class="muted">Humboldt benchmark report · {generated}</p>
<h1>Workload-aware routing serves {cap_gain:.0f}% more conversations on the same GPUs</h1>
<p>Humboldt routes each inference request to the backend with the lowest expected time to first token: network
distance, queue depth, and how much of the prompt that GPU already holds in its KV cache. Conversations and agent
loops stay where their context is warm, unless moving them is clearly faster. This report compares it with the load
balancers GPU clouds commonly use today, on identical hardware.</p>
<div class="tiles">{tiles_html}</div>

<h2>1. Capacity at a latency target</h2>
<p>As load rises, the baselines miss the {slo:g}s p95 target first. The best of them
({LABEL[base_cap_name]}) holds it up to {cap[base_cap_name]:g} new conversations per second; Humboldt holds it up to
{cap['humboldt']:g}. Put the other way: the same traffic at the same latency needs about
<b>{fewer_gpus:.0f}% fewer GPUs</b>.</p>
{capacity_chart(sim, slo)}
<details><summary>Table: p95 TTFT (s) by load, all policies</summary><table><tr><th>Sessions/s</th>{''.join(f'<th>{LABEL[p]}</th>' for p in BASELINES + ['humboldt'])}</tr>{sweep_rows}</table></details>

<h3>Where the gain comes from</h3>
<p>Reduction in p95 time to first token against the best baseline for each workload, at
{cfg['rate_sessions_per_s']:.1f} sessions/s. The gain tracks how much context requests share. One-shot unique prompts
(the control) gain nothing from caching; Humboldt matches the best baseline there.</p>
{reduction_chart(sim['workloads'])}
{wl_tables}
{live_html}

<h2>{'3' if live else '2'}. What it is worth</h2>
<p>Illustration for a fleet of <b>{fleet_gpus:,} GPUs at ${gpu_hour:.2f}/GPU-hour</b>: serving today's traffic at the
same latency with {fewer_gpus:.0f}% fewer GPUs frees capacity worth about <b>${annual / 1e6:,.1f}M a year</b>,
either as cost avoided or as extra paying traffic on the existing fleet.</p>
<p>Spillover: at {sp['rate']:g} sessions/s (beyond the four-GPU fleet's limit) adding one partner GPU behind
Humboldt brings p95 TTFT from {sp['humboldt_4_gpus']['ttft_p95_s']:.1f}s to
{sp['humboldt_4_plus_partner']['ttft_p95_s']:.1f}s, with {sp['humboldt_4_plus_partner']['partner_share'] * 100:.0f}%
of requests overflowing. The best baseline on four GPUs sits at {sp['best_baseline_4_gpus']['ttft_p95_s']:.1f}s.</p>

<h2>Method and assumptions</h2>
<ul>
<li>Discrete-event simulation of {len(backends)} GPU servers at two sites (London, Virginia), each with {b0['slots']}
concurrent slots, prefill {b0['prefill_tps']:g} tokens/s per slot, decode {b0['decode_tps']:g} tokens/s per sequence,
and a {b0['cache_tokens']:,}-token prefix KV cache (LRU, {cfg['block_tokens']}-token blocks). Roughly an 8B model on one H100.</li>
<li>Callers in London (40%), Frankfurt (25%) and Virginia (35%); round trips {', '.join(f'{k} {v:g} ms' for k, v in list(cfg['rtt_ms'].items())[:4])}, ….</li>
<li>Closed-loop sessions: each turn waits for the previous reply plus a think time. Workloads: multi-turn chat with
shared app prompts, agent loops with long shared system prompts and tool outputs, RAG over a shared document set, and
one-shot unique prompts as a control.</li>
<li>Every policy runs on identical hardware. Humboldt's view of each cache is an estimate built only from its own
routing history, assuming {cfg['index_capacity_factor'] * 100:.0f}% of the real capacity. Results are means over
{len(cfg['seeds'])} random seeds of {cfg['duration_s']}s of arrivals.</li>
<li>The router code in the simulation is the same code that runs in the live gateway.</li>
</ul>
<h3>Limits of this evidence</h3>
<ul>
<li>This is a model, not a customer's fleet. The size of the gain depends on how much context the traffic shares;
the pilot replaces these assumptions with a replay of the customer's own anonymised traffic trace.</li>
<li>Decode speed is modelled as constant per sequence; real batching slows decode as GPUs fill, which tends to
increase the value of avoiding recomputation but is not modelled here.</li>
<li>Baselines assume prefix caching is enabled on every server. Fleets without it would see larger gains.</li>
</ul>
<p class="muted">Pilot terms: measured on a live slice of traffic against a concurrent control group, split by
session. No measured improvement, no fee.</p>
</main></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="results/sim_results.json")
    ap.add_argument("--live", default="results/live_results.json")
    ap.add_argument("--fleet-gpus", type=int, default=512)
    ap.add_argument("--gpu-hour", type=float, default=2.50)
    ap.add_argument("--out", default="results/report.html")
    a = ap.parse_args(argv)
    sim = json.loads(Path(a.sim).read_text())
    live = json.loads(Path(a.live).read_text()) if a.live and Path(a.live).exists() else None
    Path(a.out).write_text(build(sim, live, a.fleet_gpus, a.gpu_hour))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
