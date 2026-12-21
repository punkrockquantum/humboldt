"""Live benchmark: replay a workload through a running Humboldt gateway.

    python -m bench.live --gateway http://localhost:8000 --mix mixed --rate 1.0 --duration 120

For each policy it resets the gateway (and any mock backends), replays the same
sessions with the policy forced via X-Humboldt-Policy, and measures TTFT at the
client. Requires `allow_policy_override: true` in the gateway config.

--time-scale must match the mocks' --time-scale; reported times are converted
back to real-time-equivalent seconds. Admin endpoints (reset, stats) are reached
with the token in HUMBOLDT_ADMIN_TOKEN, matching the gateway's admin_token_env.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx

from humboldt.sim import pct
from humboldt.workloads import generate, segment_text


async def run_session(client, gw, sess, policy, ts, out, model, stop_at=None):
    await asyncio.sleep(sess.start_s * ts)
    messages = []
    for turn in sess.turns:
        if stop_at and time.perf_counter() >= stop_at:
            return
        if turn.keep_tokens is not None:          # trace says the context was rewritten: cut it back
            left, kept = turn.keep_tokens * 4, []
            for m in messages:
                if left <= 0:
                    break
                kept.append({**m, "content": m["content"][:left]})
                left -= len(m["content"])
            messages = kept
        if len(turn.new_segments) > 1 and sess.kind in ("mooncake", "copilot"):
            # trace blocks become one message; equal leading blocks give equal leading text
            messages.append({"role": "user", "content": "".join(segment_text(sid, t) for sid, t in turn.new_segments)})
        else:
            for seg_id, tokens in turn.new_segments:
                role = "system" if seg_id.startswith("sys-") else "user"
                messages.append({"role": role, "content": segment_text(seg_id, tokens)})
        body = {"model": model, "messages": messages, "max_tokens": turn.output_tokens, "stream": True}
        if sess.kind in ("mooncake", "copilot"):
            body["ignore_eos"] = True             # vLLM: produce exactly the trace's output length
        headers = {"x-session-id": sess.sid, "x-client-region": sess.region}
        if policy != "gateway":   # "gateway" = use the gateway's own routing, including any A/B split
            headers["x-humboldt-policy"] = policy
        t0 = time.perf_counter()
        ttft, parts, backend, usage = None, [], None, None
        try:
            async with client.stream("POST", gw + "/v1/chat/completions", json=body, headers=headers) as r:
                backend = r.headers.get("x-humboldt-backend")
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line.endswith("[DONE]"):
                        continue
                    ev = json.loads(line[5:])
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content")
                        if piece:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            parts.append(piece)
        except httpx.HTTPError:
            out.append({"error": True})
            return
        e2e = time.perf_counter() - t0
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        out.append({"kind": sess.kind, "region": sess.region, "backend": backend,
                    "ttft_s": (ttft or e2e) / ts, "e2e_s": e2e / ts,
                    "prompt_tokens": (usage or {}).get("prompt_tokens", 0), "cached_tokens": cached or 0})
        messages.append({"role": "assistant", "content": "".join(parts)})
        if stop_at and time.perf_counter() + turn.think_s * ts >= stop_at:
            return                                # the next call would come after the cut-off
        await asyncio.sleep(turn.think_s * ts)


async def run_policy(gw, sessions, policy, ts, model, stop_s=None):
    admin = {"x-humboldt-admin": os.environ["HUMBOLDT_ADMIN_TOKEN"]} if os.environ.get("HUMBOLDT_ADMIN_TOKEN") else {}
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=2000), headers=admin) as c:
        if policy == "gateway":
            pass
        else:
            await c.post(gw + "/humboldt/reset")
        for b in ([] if policy == "gateway" else (await c.get(gw + "/humboldt/backends")).json()):
            try:
                await c.post(b["url"].rstrip("/") + "/admin/reset", timeout=5)
            except httpx.HTTPError:
                pass   # real backends have no reset endpoint; caches stay warm
        out: list = []
        stop_at = time.perf_counter() + stop_s * ts if stop_s else None
        await asyncio.gather(*(run_session(c, gw, s, policy, ts, out, model, stop_at) for s in sessions))
        gw_stats = (await c.get(gw + "/humboldt/stats")).json()
    ok = [r for r in out if not r.get("error")]
    ttft = [r["ttft_s"] for r in ok]
    prompt = sum(r["prompt_tokens"] for r in ok)
    arm = gw_stats.get("arms", {}).get(policy, {})
    return {
        "requests": len(ok), "errors": len(out) - len(ok),
        "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95), "ttft_p99_s": pct(ttft, 99),
        "e2e_p50_s": pct([r["e2e_s"] for r in ok], 50),
        "cache_hit_rate": sum(r["cached_tokens"] for r in ok) / prompt if prompt else 0.0,
        "router_overhead_p50_ms": arm.get("router_overhead_p50_ms"),
        "router_overhead_p99_ms": arm.get("router_overhead_p99_ms"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--mix", default="mixed")
    ap.add_argument("--trace", default=None,
                    help="replay a real trace instead: copilot, or a Mooncake trace name such as conversation_trace")
    ap.add_argument("--load", type=float, default=1.0,
                    help="with --trace: share of Copilot sessions, or Mooncake speed-up factor")
    ap.add_argument("--window", type=int, default=0, help="with --trace: which 15-minute window (0, 1, ...)")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--stop-after", type=float, default=None,
                    help="send no new calls after this many seconds (long agent sessions otherwise run on)")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--policies", default="round_robin,least_loaded,geo_round_robin,humboldt",
                    help='comma list; "gateway" sends no policy header, so the gateway\'s own routing and A/B split apply')
    ap.add_argument("--model", default="mock-model")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/live_results.json")
    a = ap.parse_args(argv)
    if a.trace:
        from bench.real_eval import BALANCED, sessions as trace_sessions
        sessions = [s for s in trace_sessions(a.trace, a.window, BALANCED, a.load) if s.start_s < a.duration]
    else:
        sessions = generate(a.mix, a.rate, a.duration, seed=a.seed)
    results = {}
    for p in a.policies.split(","):
        t = time.time()
        results[p] = asyncio.run(run_policy(a.gateway, sessions, p, a.time_scale, a.model, a.stop_after))
        print(f"[live] {p:16} p50 {results[p]['ttft_p50_s']:.2f}s  p95 {results[p]['ttft_p95_s']:.2f}s  "
              f"hit {results[p]['cache_hit_rate']:.2f}  overhead p50 {results[p]['router_overhead_p50_ms']}ms "
              f"({time.time() - t:.0f}s)")
    payload = {"config": vars(a), "sessions": len(sessions), "policies": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
