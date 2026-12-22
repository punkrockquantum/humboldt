"""Mock inference backend that behaves like a vLLM server with prefix caching.

    python -m humboldt.mock --name lon-1 --site london --port 9001

It uses the calibrated GPU model of the simulator (batching, prefill of uncached tokens,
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
from .engine import EngineParams, GPUEngine
from .fleetsim import RTT_MS
from .workloads import segment_text


MODEL = "meta-llama/Llama-3.1-8B-Instruct"        # what the calibrated GPU model represents


class _Job:
    def __init__(self, output_tokens):
        loop = asyncio.get_running_loop()
        self.output_tokens, self.start_at = output_tokens, 0.0
        self.first, self.done = loop.create_future(), loop.create_future()


class _LiveEngine:
    """Runs the calibrated GPU model against the wall clock (scaled)."""
    def __init__(self, params: EngineParams, time_scale: float, on_change):
        self.e, self.ts, self.on_change = GPUEngine(params), time_scale, on_change
        self.t0, self.timer = None, None

    def now(self) -> float:
        t = asyncio.get_running_loop().time()
        self.t0 = t if self.t0 is None else self.t0
        return (t - self.t0) / self.ts

    def tick(self, now: float | None = None) -> None:
        for kind, job, _ in self.e.advance(self.now() if now is None else now):
            fut = job.first if kind == "first_token" else job.done
            if not fut.done():
                fut.set_result(None)
        self.on_change()
        if self.timer:
            self.timer.cancel()
        nxt = self.e.next_event()
        self.timer = None if nxt is None else asyncio.get_running_loop().call_later(
            max(0.0, (nxt - self.now()) * self.ts), self.tick)

    def submit(self, job, prefill, ctx, new_kv) -> None:
        now = self.now()              # one instant for both: anything finishing between two readings would be lost
        self.tick(now)
        self.e.submit(now, job, prefill, job.output_tokens, ctx, new_kv)
        self.tick()

    def progress(self, job) -> float:
        self.tick()
        for r in self.e.running:
            if r.job is job:
                return 1 - r.out_left / max(1, job.output_tokens)
        return 1.0


def create_app(name="mock", site="london", params: EngineParams | None = None, block_tokens=64,
               time_scale=1.0, rtt_ms=None) -> FastAPI:
    app = FastAPI(title=f"mock-{name}")
    params = params or EngineParams.h100_llama8b_calibrated()
    cache = LRUBlockCache(params.kv_tokens // block_tokens)
    rtt = rtt_ms if rtt_ms is not None else RTT_MS
    m = {"prompt": 0, "cached": 0, "requests": 0}
    # running requests take memory first; the prefix cache gets what is left
    eng = _LiveEngine(params, time_scale, lambda: cache.resize(max(1, int(eng.e.free_kv()) // block_tokens)))

    def net_s(region: str | None) -> float:
        if not region or region == site:
            return rtt.get((site, site), 0.0) / 1000
        return rtt.get((region, site), rtt.get((site, region), 100.0)) / 1000

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}

    @app.get("/metrics")
    async def metrics():
        hit = m["cached"] / m["prompt"] if m["prompt"] else 0.0
        usage = min(1.0, eng.e.active_kv() / params.kv_tokens)
        return PlainTextResponse(
            f'vllm:num_requests_running{{model_name="{MODEL}"}} {len(eng.e.running)}\n'
            f'vllm:num_requests_waiting{{model_name="{MODEL}"}} {len(eng.e.waiting)}\n'
            f'vllm:gpu_cache_usage_perc{{model_name="{MODEL}"}} {usage:.4f}\n'
            f'vllm:prefix_cache_hit_rate{{model_name="{MODEL}"}} {hit:.4f}\n'
            f'vllm:request_success_total{{model_name="{MODEL}"}} {m["requests"]}\n')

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
            """Yields ('first', cached tokens) when the prompt is processed, then ('tok', text)."""
            await asyncio.sleep(one_way)                     # request travels to the GPU
            cached = min(ptoks, cache.match(hashes) * block_tokens)
            m["prompt"] += ptoks
            m["cached"] += cached
            job = _Job(out_tokens)
            eng.submit(job, max(1, ptoks - cached), ptoks, max(0, ptoks - cached))
            await job.first
            cache.touch(hashes)
            yield "first", cached
            sent = 4 * 4
            yield "tok", reply[:sent]
            while not job.done.done():
                await asyncio.wait([job.done], timeout=0.1)
                upto = len(reply) if job.done.done() else int(len(reply) * eng.progress(job))
                if upto > sent:
                    yield "tok", reply[sent:upto]
                    sent = upto
            if sent < len(reply):
                yield "tok", reply[sent:]
            cache.touch(chain_hashes(text + f"<|assistant|>{reply}", block_tokens))
            m["requests"] += 1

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
                                 "model": body.get("model", MODEL),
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
                chunk = {"id": rid, "object": "chat.completion.chunk", "model": body.get("model", MODEL),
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
    ap.add_argument("--time-scale", type=float, default=1.0, help="<1 runs faster than real time")
    a = ap.parse_args(argv)
    app = create_app(a.name, a.site, time_scale=a.time_scale)
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
