"""Record a session from the real gateway, for the console to play back when no gateway is running.

    python scripts/record_demo.py        # about 5 minutes; writes humboldt/ui/recorded.json

Starts `humboldt demo`, signs in, and saves what the console's own endpoints return. Nothing is edited except
that scores are dropped from the decision log, and addresses of the simulated servers are left out.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

from humboldt.catalog import GPUS, MODELS, estimate
from humboldt.demo import free_port

OUT = Path(__file__).resolve().parent.parent / "humboldt/ui/recorded.json"
WARM_UP_S, FRAMES, EVERY_S = 90, 40, 4


def main():
    port = free_port()
    p = subprocess.Popen([sys.executable, "-m", "humboldt", "demo", "--port", str(port)], stdout=subprocess.PIPE, text=True)
    try:
        password = None
        for line in p.stdout:
            m = re.search(r"Sign in\s+demo\s+(\S+)", line)
            if m:
                password = m[1]
                break
        c = httpx.Client(base_url=f"http://127.0.0.1:{port}/humboldt", headers={"x-humboldt-console": "1"}, timeout=30)
        c.post("/auth/login", json={"username": "demo", "password": password}).raise_for_status()
        get = lambda path: c.get(path).raise_for_status().json()
        time.sleep(WARM_UP_S)
        t0, frames, log = time.time(), [], {}
        for _ in range(FRAMES):
            stats = get("/stats")
            frames.append({"t": round(time.time() - t0, 1), "inflight": {b["name"]: b["inflight"] for b in stats["backends"]},
                           "arms": {k: {a: round(v, 4) if isinstance(v, float) else v for a, v in arm.items()} for k, arm in stats["arms"].items()},
                           "verdict": get("/pilot")["verdict"]})
            for d in get("/decisions?n=500"):
                log[(d["t"], d["session"])] = {"t": round(d["t"] - t0, 2), **{k: d[k] for k in ("session", "region", "arm", "backend", "reason", "est_cached_tokens")},
                                               "est_ttft_s": round(d["est_ttft_s"], 3) if d["est_ttft_s"] is not None else None}
            time.sleep(EVERY_S)
        connectors = get("/connectors")
        for b in connectors:
            b["url"] = f"http://{b['name']}.demo"
            b.pop("inflight", None)
        rollout = get("/rollout")
        rec = {"recorded_at": round(t0), "frames": frames, "connectors": connectors, "routing": get("/routing"),
               "rollout": {k: v for k, v in rollout.items() if k not in ("arms", "shadow")}, "plan": get("/pilot")["plan"], "trust": get("/trust"),
               "decisions": sorted(log.values(), key=lambda d: d["t"])[-900:],
               "estimates": {"api": estimate("api", "x"), **{f"{g}|{m}|{n or ''}": estimate(g, m, n) for g in GPUS if g != "api" for m in MODELS for n in (None, 1, 2, 4, 8)}}}
        OUT.write_text(json.dumps(rec, separators=(",", ":")))
        print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(rec['decisions'])} decisions)")
    finally:
        p.terminate()
        p.wait(20)


if __name__ == "__main__":
    main()
