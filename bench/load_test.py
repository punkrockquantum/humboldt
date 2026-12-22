"""Gateway overhead under load: how much time Humboldt itself adds per request.

    python -m bench.load_test --rates 100,250,500 --duration 20

Starts fast mock backends and the gateway in this process's machine, sends
requests with realistic prompt sizes at fixed rates, and reads the gateway's own
measure of routing overhead (time from receiving a request to sending it on).
Run on the machine size you would deploy on; one Python worker per gateway.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def fire(rate, duration, gw, prompt_tokens, sessions):
    lat, errors, sent = [], 0, 0
    sem = asyncio.Semaphore(2000)
    async with httpx.AsyncClient(timeout=60, limits=httpx.Limits(max_connections=2000)) as c:
        async def one(i):
            nonlocal errors
            sid = f"s{i % sessions}"
            body = {"model": "m", "max_tokens": 8, "stream": False,
                    "messages": [{"role": "system", "content": "x" * 8000},
                                 {"role": "user", "content": (sid + " ") * (prompt_tokens * 4 // (len(sid) + 1))}]}
            async with sem:
                t = time.perf_counter()
                try:
                    r = await c.post(gw + "/v1/chat/completions", json=body, headers={"x-session-id": sid})
                    r.raise_for_status()
                    lat.append(time.perf_counter() - t)
                except httpx.HTTPError:
                    errors += 1
        tasks, t0 = [], time.perf_counter()
        while time.perf_counter() - t0 < duration:
            tasks.append(asyncio.create_task(one(sent)))
            sent += 1
            await asyncio.sleep(random.expovariate(rate))
        await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0
    return sent / elapsed, errors, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="100,250,500")
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--backends", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=6000)
    ap.add_argument("--out", default="results/load_test.json")
    a = ap.parse_args()
    procs, backends = [], []
    token = "load-test-token"
    env = {**os.environ, "HUMBOLDT_LOAD_TOKEN": token}
    for i in range(a.backends):
        port = free_port()
        procs.append(subprocess.Popen([sys.executable, "-m", "humboldt.mock", "--name", f"m{i}", "--port", str(port),
                                       "--time-scale", "0.001"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        backends.append({"name": f"m{i}", "url": f"http://127.0.0.1:{port}", "site": "london" if i % 2 == 0 else "virginia"})
    cfg_path = Path("results/.load_test_gateway.yaml")
    cfg_path.write_text(yaml.safe_dump({"policy": "humboldt", "scrape_interval_s": 1, "admin_token_env": "HUMBOLDT_LOAD_TOKEN",
                                        "rtt_ms": {"london": {"london": 2, "virginia": 75}}, "backends": backends}))
    gport = free_port()
    procs.append(subprocess.Popen([sys.executable, "-m", "humboldt.gateway", "--config", str(cfg_path), "--port", str(gport)],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    gw = f"http://127.0.0.1:{gport}"
    try:
        from humboldt.demo import wait_until_up
        for b in backends:
            wait_until_up(b["url"] + "/metrics", procs)
        wait_until_up(gw + "/healthz", procs)
        results = []
        for rate in [float(x) for x in a.rates.split(",")]:
            httpx.post(gw + "/humboldt/reset", headers={"x-humboldt-admin": token})
            achieved, errors, lat = asyncio.run(fire(rate, a.duration, gw, a.prompt_tokens, sessions=2000))
            st = httpx.get(gw + "/humboldt/stats", headers={"x-humboldt-admin": token}).json()["arms"].get("humboldt", {})
            lat.sort()
            row = {"target_rps": rate, "achieved_rps": round(achieved, 1), "errors": errors,
                   "router_overhead_p50_ms": round(st.get("router_overhead_p50_ms") or 0, 2),
                   "router_overhead_p99_ms": round(st.get("router_overhead_p99_ms") or 0, 2),
                   "client_latency_p50_ms": round(lat[len(lat) // 2] * 1000, 1) if lat else None,
                   "client_latency_p99_ms": round(lat[int(len(lat) * 0.99)] * 1000, 1) if lat else None}
            results.append(row)
            print(row, flush=True)
        if results[0]["errors"] or not results[0]["client_latency_p50_ms"]:
            raise SystemExit("Requests failed at the lowest rate, so nothing was written.")
        Path(a.out).write_text(json.dumps({"cpu_count": os.cpu_count(), "prompt_tokens": a.prompt_tokens,
                                           "backends": a.backends, "results": results}, indent=1))
    finally:
        for p in procs:
            p.terminate()
        cfg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
