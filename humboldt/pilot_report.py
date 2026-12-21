"""The pilot report: agreed criteria, method, measured result and verdict, on one page."""
from __future__ import annotations

import html
import time
from datetime import datetime, timezone

from .rollout import METRIC_NAMES, settings

NAMES = {"humboldt": "Humboldt", "geo_round_robin": "Nearest site, then take turns", "least_loaded": "Least loaded",
         "round_robin": "Take turns", "geo_least_loaded": "Nearest site, then least loaded", "llmd": "llm-d (default scheduler)",
         "session_affinity": "Sticky sessions", "cache_aware_local": "Cache-aware, nearest site only"}


def _d(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%d %b %Y %H:%M UTC") if ts else "not recorded"


def render(cfg, router, verdict: dict) -> str:
    plan, r = cfg.pilot or {}, settings(cfg)
    e = lambda x: html.escape(str(x if x not in (None, "") else "not set"))
    status = verdict.get("status", "no plan")
    colour = {"met": "#0b7a3e", "not met": "#a3271f"}.get(status, "#6b5b00")
    rows = ""
    if "change" in verdict:
        rows = (f"<tr><td>Current setup ({e(NAMES.get(r['control_policy'], r['control_policy']))})</td><td>{verdict['control_value_s']:.3f} s</td></tr>"
                f"<tr><td>Humboldt</td><td>{verdict['humboldt_value_s']:.3f} s</td></tr>"
                f"<tr><td>Change</td><td>{verdict['change'] * 100:+.1f}% (95% range {verdict['ci95'][0] * 100:+.1f}% to {verdict['ci95'][1] * 100:+.1f}%)</td></tr>"
                f"<tr><td>Agreed target</td><td>{verdict['target_change'] * 100:+.0f}% or better</td></tr>"
                f"<tr><td>Requests per side</td><td>{verdict['requests_per_side']:,}</td></tr>")
    arms = "".join(f"<tr><td>{e(NAMES.get(k, k))}</td><td>{v.requests:,}</td><td>{v.errors:,}</td></tr>" for k, v in router.arms.items())
    stopped = (cfg.rollout or {}).get("stopped")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Pilot report</title>
<style>body{{font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#1b1b1b;max-width:820px;margin:40px auto;padding:0 24px}}
h1{{font-size:28px;margin:0 0 4px}}h2{{font-size:18px;margin:32px 0 8px}}table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:7px 8px;border-bottom:1px solid #ddd}}.v{{font-size:22px;font-weight:700;color:{colour}}}
.muted{{color:#666}}</style></head><body>
<p class="muted">Pilot report, generated {_d(time.time())}</p>
<h1>{e(plan.get('customer') or 'Pilot')}</h1>
<p class="v">Verdict: {e(status)}</p><p>{e(verdict.get('detail', ''))}</p>
<h2>Agreed before the pilot started</h2><table>
<tr><td>Success measure</td><td>{e(METRIC_NAMES.get(plan.get('metric')))}</td></tr>
<tr><td>Target</td><td>{e(plan.get('target_improvement_pct'))}% better than the current setup</td></tr>
<tr><td>Minimum requests per side</td><td>{e(plan.get('min_requests'))}</td></tr>
<tr><td>Period</td><td>{e(plan.get('start'))} to {e(plan.get('end'))}</td></tr>
<tr><td>Pilot fee</td><td>{e(plan.get('pilot_fee'))}</td></tr>
<tr><td>If the target is met</td><td>{e(plan.get('conversion'))}</td></tr>
<tr><td>Agreed on</td><td>{_d(plan.get('agreed_at'))}</td></tr></table>
<h2>Result</h2><table>{rows or '<tr><td>Not enough requests yet.</td></tr>'}</table>
<h2>Method</h2>
<p>Work was split by workflow (or by session, for clients that send no workflow ID) between Humboldt and the current setup ({e(NAMES.get(r['control_policy'], r['control_policy']))}), running at the same time on the same servers, so each stayed on one side. Timings were taken at the gateway for every request; workflow completion is counted only when the client reports it. The 95% range comes from 400 bootstrap resamples of whole workflows or conversations. The target counts as met only if the measured change reaches it and the whole 95% range is an improvement.</p>
<p>Rollout: {e(r['mode'])}{f", safety switch tripped: {e(stopped['reason'])} ({_d(stopped['at'])})" if stopped else ""}.</p>
<h2>Requests by side</h2><table><tr><th>Side</th><th>Requests</th><th>Errors</th></tr>{arms}</table>
<h2>Data handling</h2>
<p>Prompts and responses were forwarded to the customer's servers and not stored. Humboldt kept only prefix hashes, token counts and timings, in memory. See the trust document for detail.</p>
</body></html>"""
