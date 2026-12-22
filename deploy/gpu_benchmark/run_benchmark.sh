#!/usr/bin/env bash
# Replay real traces through the gateway against real GPUs, for every router, then compare
# with the simulator's prediction for the same fleet.
#   1. Start vLLM on each GPU machine with start_vllm.sh (e.g. 4 in an EU region, 4 in a US region).
#   2. List them in deploy/gpu_benchmark/fleet.yaml (copy fleet.example.yaml), with real round-trip
#      times from where you run this script (measure with ping or the console's connection test).
#      Check them first: humboldt check http://EU_HOST_1:8000=eu http://US_HOST_1:8000=us
#   3. Run this script from a machine near your "callers".
set -euo pipefail
cd "$(dirname "$0")/../.."
export HUMBOLDT_ADMIN_TOKEN="${HUMBOLDT_ADMIN_TOKEN:-$(python -c 'import secrets;print(secrets.token_urlsafe(24))')}"
python -m humboldt.gateway --config deploy/gpu_benchmark/fleet.yaml --port 8000 & GW=$!
trap 'kill $GW' EXIT
for _ in $(seq 1 50); do curl -sf localhost:8000/healthz >/dev/null && break; sleep 0.2; done
for TRACE in conversation_trace copilot; do
  LOAD=$([ "$TRACE" = copilot ] && echo 0.2 || echo 2)
  python -m bench.live --gateway http://localhost:8000 --trace "$TRACE" --load "$LOAD" --duration 900 --stop-after 900 --max-prompt 120000 \
    --policies geo_least_loaded,llmd,humboldt --model "$(python -c "import yaml;print(yaml.safe_load(open('deploy/gpu_benchmark/fleet.yaml'))['backends'][0].get('model','meta-llama/Llama-3.1-8B-Instruct'))")" \
    --out "results/gpu_${TRACE}.json"
done
python -m bench.compare_gpu_vs_sim     # measured against simulated, per router
