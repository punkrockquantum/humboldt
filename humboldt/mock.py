"""Mock inference backend that behaves like a vLLM server with prefix caching.

    python -m humboldt.mock --name lon-1 --site london --port 9001

It uses the timing model of the simulator (slots, prefill of uncached tokens,
decode at a fixed rate, LRU prefix cache) and emulates network distance from
the caller using X-Client-Region. It exposes vLLM-style Prometheus metrics, so
the gateway scrapes it exactly as it would scrape a real vLLM server.

Use it to test the router end to end without GPUs. Swap in real vLLM / SGLang
endpoints by editing the gateway config; nothing else changes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from .prefix import LRUBlockCache, approx_tokens, chain_hashes, messages_to_text
from .sim import default_cluster
from .workloads import segment_text


def create_app(name="mock", site="london", slots=16, prefill_tps=4000.0, decode_tps=50.0,
               cache_tokens=400_000, block_tokens=64, time_scale=1.0, rtt_ms=None) -> FastAPI:
    app = FastAPI(title=f"mock-{name}")
    cache = LRUBlockCache(cache_tokens // block_tokens)
    sem = asyncio.Semaphore(slots)
    rtt = rtt_ms if rtt_ms is not None else default_cluster().rtt_ms
    m = {"running": 0, "waiting": 0, "prompt": 0, "cached": 0, "requests": 0}

    def net_s(region: str | None) -> float:
        if not region or region == site:
            return rtt.get((site, site), 0.0) / 1000
        return rtt.get((region, site), rtt.get((site, region), 100.0)) / 1000

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "mock-model", "object": "model"}]}

    @app.get("/metrics")
    async def metrics():
        hit = m["cached"] / m["prompt"] if m["prompt"] else 0.0
        usage = len(cache) / cache.capacity
        return PlainTextResponse(
            f'vllm:num_requests_running{{model_name="mock-model"}} {m["running"]}\n'
            f'vllm:num_requests_waiting{{model_name="mock-model"}} {m["waiting"]}\n'
            f'vllm:gpu_cache_usage_perc{{model_name="mock-model"}} {usage:.4f}\n'
            f'vllm:prefix_cache_hit_rate{{model_name="mock-model"}} {hit:.4f}\n'
            f'vllm:request_success_total{{model_name="mock-model"}} {m["requests"]}\n')

    @app.post("/admin/reset")
    async def reset():
        cache.clear()
        for k in ("prompt", "cached", "requests"):
            m[k] = 0
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        text = messages_to_text(body.get("messages", []))
        hashes = chain_hashes(text, block_tokens)
        ptoks = approx_tokens(text)
        out_tokens = int(body.get("max_tokens") or 128)
        one_way = net_s(request.headers.get("x-client-region")) / 2 * time_scale
        rid = "chatcmpl-" + uuid.uuid4().hex[:16]
        reply = segment_text(rid, out_tokens)

        async def run():
            """Yields (event, payload): ('first', None) after prefill, then ('tok', text)."""
            await asyncio.sleep(one_way)                     # request travels to the GPU
            m["waiting"] += 1
            await sem.acquire()
            m["waiting"] -= 1
            m["running"] += 1
            try:
                cached = min(ptoks, cache.match(hashes) * block_tokens)
                cache.touch(hashes)
                m["prompt"] += ptoks
                m["cached"] += cached
                await asyncio.sleep(max(1, ptoks - cached) / prefill_tps * time_scale)
                yield "first", cached
                step = 4
                for i in range(0, len(reply), step * 4):
                    await asyncio.sleep(step / decode_tps * time_scale)
                    yield "tok", reply[i:i + step * 4]
                cache.touch(chain_hashes(text + f"<|assistant|>{reply}", block_tokens))
                m["requests"] += 1
            finally:
                m["running"] -= 1
                sem.release()

        def usage(cached):
            return {"prompt_tokens": ptoks, "completion_tokens": out_tokens,
                    "total_tokens": ptoks + out_tokens, "prompt_tokens_details": {"cached_tokens": cached}}

        if not body.get("stream"):
            cached = 0
            async for ev, val in run():
                if ev == "first":
                    cached = val
            await asyncio.sleep(one_way)
            return JSONResponse({"id": rid, "object": "chat.completion", "created": int(time.time()),
                                 "model": body.get("model", "mock-model"),
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": reply}}],
                                 "usage": usage(cached)},
                                headers={"x-backend": name})

        async def sse():
            cached = 0
            first = True
            async for ev, val in run():
                if ev == "first":
                    cached = val
                    await asyncio.sleep(one_way)             # first token travels back
                    continue
                delta = {"content": val}
                if first:
                    delta["role"] = "assistant"
                    first = False
                chunk = {"id": rid, "object": "chat.completion.chunk", "model": body.get("model", "mock-model"),
                         "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {"id": rid, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage(cached)}
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream", headers={"x-backend": name})

    return app


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mock")
    ap.add_argument("--site", default="london")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--prefill-tps", type=float, default=4000.0)
    ap.add_argument("--decode-tps", type=float, default=50.0)
    ap.add_argument("--cache-tokens", type=int, default=400_000)
    ap.add_argument("--time-scale", type=float, default=1.0, help="<1 runs faster than real time")
    a = ap.parse_args(argv)
    app = create_app(a.name, a.site, a.slots, a.prefill_tps, a.decode_tps, a.cache_tokens,
                     time_scale=a.time_scale)
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
