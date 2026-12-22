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
import time
from pathlib import Path

from humboldt.examples import EVEN, sessions as trace_sessions
from humboldt.loadgen import run_policy
from humboldt.workloads import generate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--mix", default="mixed")
    ap.add_argument("--trace", default=None,
                    help="replay a real trace instead: copilot, or a Mooncake trace name such as conversation_trace")
    ap.add_argument("--load", type=float, default=1.0,
                    help="with --trace: share of Copilot sessions, or Mooncake speed-up factor")
    ap.add_argument("--window", type=int, default=0, help="with --trace: which 15-minute window (0, 1, ...)")
    ap.add_argument("--max-prompt", type=int, default=None,
                    help="with --trace copilot: leave out calls with longer prompts than the model accepts")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--stop-after", type=float, default=None,
                    help="send no new calls after this many seconds (long agent sessions otherwise run on)")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--policies", default="round_robin,least_loaded,geo_round_robin,humboldt",
                    help='comma list; "gateway" sends no policy header, so the gateway\'s own routing and A/B split apply')
    ap.add_argument("--model", default="mock-model")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="results/live.json")
    a = ap.parse_args(argv)
    if a.trace:
        sessions = [s for s in trace_sessions(a.trace, a.window, EVEN, a.load, a.max_prompt) if s.start_s < a.duration]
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
