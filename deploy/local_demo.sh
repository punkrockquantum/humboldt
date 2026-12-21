#!/usr/bin/env bash
# End-to-end demo with no GPUs: 4 mock vLLM-style backends + the gateway,
# then a live benchmark of every policy. Writes results/live_results.json.
set -euo pipefail
cd "$(dirname "$0")/.."

TS="${TIME_SCALE:-0.2}"        # 0.2 = runs 5x faster than real time
DURATION="${DURATION:-120}"
RATE="${RATE:-1.0}"
export HUMBOLDT_ADMIN_TOKEN="${HUMBOLDT_ADMIN_TOKEN:-$(python -c 'import secrets;print(secrets.token_urlsafe(24))')}"
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; }
trap cleanup EXIT

python -m humboldt.mock --name lon-1 --site london   --port 9001 --time-scale "$TS" & PIDS+=($!)
python -m humboldt.mock --name lon-2 --site london   --port 9002 --time-scale "$TS" & PIDS+=($!)
python -m humboldt.mock --name va-1  --site virginia --port 9003 --time-scale "$TS" & PIDS+=($!)
python -m humboldt.mock --name va-2  --site virginia --port 9004 --time-scale "$TS" & PIDS+=($!)
python -m humboldt.gateway --config config/example.yaml --port 8000 --time-scale "$TS" & PIDS+=($!)

for _ in $(seq 1 50); do curl -sf localhost:8000/healthz >/dev/null && break; sleep 0.2; done

python -m bench.live --gateway http://localhost:8000 --mix mixed --rate "$RATE" \
  --duration "$DURATION" --time-scale "$TS"
