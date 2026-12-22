"""Replays sessions through a running gateway as real HTTP requests. Used by the demo and bench.live."""
from __future__ import annotations

import asyncio
import json
import os
import time

import httpx

from .stats import pct
from .workloads import segment_text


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
                if r.status_code >= 400:            # a refusal is quick; it must never count as a fast answer
                    out.append({"error": True, "status": r.status_code, "detail": (await r.aread()).decode(errors="replace")[:200]})
                    return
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
    if not ok:
        raise RuntimeError(f"Every request failed. The first error: {out[0] if out else 'no requests were sent'}")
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
