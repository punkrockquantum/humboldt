"""humboldt demo: a live fleet on this machine, no GPUs needed.

Four simulated H100 servers (two in London, two in Virginia), the real gateway and console, and real
GitHub Copilot agent traffic sent as HTTP requests. Runs five times faster than real time; the times
shown are converted back. Everything stops, and nothing is left behind, when you press Ctrl-C.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

SERVERS = [("lon-1", "london"), ("lon-2", "london"), ("va-1", "virginia"), ("va-2", "virginia")]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def demo_config(ports: list[int], mode: str) -> dict:
    return {
        "policy": "humboldt", "default_region": "london", "scrape_interval_s": 0.5, "admin_token_env": "HUMBOLDT_ADMIN_TOKEN",
        "rtt_ms": {"london": {"london": 2, "virginia": 75}, "frankfurt": {"london": 15, "virginia": 90},
                   "virginia": {"london": 75, "virginia": 2}},
        "rollout": {"mode": mode, "split_pct": 50, "control_policy": "geo_least_loaded"},
        "pilot": {"customer": "Demo (simulated servers)", "metric": "ttft_p95", "target_improvement_pct": 20, "min_requests": 500},
        "backends": [{"name": n, "url": f"http://127.0.0.1:{p}", "site": s, "provider": "vllm", "gpu": "H100-80G",
                      "model": "meta-llama/Llama-3.1-8B-Instruct", "slots": 256, "prefill_tps": 71_000,
                      "cache_tokens": 900_000, "cost_per_hour": 2.5} for (n, s), p in zip(SERVERS, ports)]}


def wait_until_up(url: str, procs: list, seconds: float = 40) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("one of the demo's processes stopped while starting")
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"{url} did not answer within {seconds:.0f} seconds")


async def traffic(gateway: str, load: float, scale: float) -> None:
    """The hour's four quarters, one after another, for as long as the demo runs."""
    from .examples import EVEN, sessions
    from .loadgen import run_policy
    n = 0
    while True:
        await run_policy(gateway, sessions("copilot", n % 4, EVEN, load), "gateway", scale, "demo", stop_s=900)
        n += 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="humboldt demo", description="A live demo on this machine. No GPUs needed.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines")
    ap.add_argument("--mode", choices=["split", "full", "shadow"], default="split",
                    help="split: half the conversations use Humboldt, half today's typical routing (default)")
    ap.add_argument("--load", type=float, default=0.25, help="share of the Copilot peak hour to replay (default 0.25)")
    ap.add_argument("--speed", type=float, default=5, help="times faster than real time (default 5)")
    ap.add_argument("--seconds", type=float, default=None, help="stop by itself after this long")
    a = ap.parse_args(argv)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((a.host, a.port))
        except OSError:
            print(f"Port {a.port} is in use. Choose another with --port, for example: humboldt demo --port {a.port + 80}")
            return 1
    from .auth import AuthStore, auth_path
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    password = "-".join(secrets.token_hex(2) for _ in range(3))
    procs: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(prefix="humboldt-demo-") as tmp:
        cfg = Path(tmp) / "demo.yaml"
        ports = [free_port() for _ in SERVERS]
        cfg.write_text(yaml.safe_dump(demo_config(ports, a.mode), sort_keys=False))
        AuthStore(auth_path(str(cfg))).set_user("demo", password)
        os.environ["HUMBOLDT_ADMIN_TOKEN"] = secrets.token_urlsafe(24)
        run = lambda *args: procs.append(subprocess.Popen([sys.executable, "-m", *args, "--time-scale", str(1 / a.speed)],
                                                          stdout=subprocess.DEVNULL))
        here = f"http://127.0.0.1:{a.port}"
        try:
            for (name, site), p in zip(SERVERS, ports):
                run("humboldt.mock", "--name", name, "--site", site, "--port", str(p))
            run("humboldt.gateway", "--config", str(cfg), "--host", a.host, "--port", str(a.port))
            wait_until_up(here + "/healthz", procs)
            for p in ports:
                wait_until_up(f"http://127.0.0.1:{p}/metrics", procs)
            print(f"""
  Humboldt is running, with real Copilot agent traffic on four simulated H100s.

    Open       http://localhost:{a.port}/ui
    Sign in    demo   {password}
    Try it     any OpenAI client, base URL http://localhost:{a.port}/v1

  Press Ctrl-C to stop.
""", flush=True)
            asyncio.run(asyncio.wait_for(traffic(here, a.load, 1 / a.speed), a.seconds))
        except (KeyboardInterrupt, asyncio.TimeoutError):
            print("\n  Stopping.", flush=True)
        except RuntimeError as e:
            print(f"The demo could not start: {e}.")
            return 1
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
