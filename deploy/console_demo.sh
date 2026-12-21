#!/usr/bin/env bash
# One-command live console demo, no GPUs needed: four simulated H100 servers, the gateway in
# a 50/50 pilot split, and continuous traffic. Open http://localhost:8000/ui and use the setup
# code printed below. Ctrl-C stops everything. Runs 5x faster than real time; times shown are
# converted back to real seconds.
#   ./deploy/console_demo.sh              real Copilot traffic if fetched, else synthetic agents
#   LOAD=0.3 ./deploy/console_demo.sh     busier
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"; TS="${TIME_SCALE:-0.2}"; LOAD="${LOAD:-0.2}"
DIR="$(mktemp -d)"           # throwaway config and admin account
export HUMBOLDT_ADMIN_TOKEN="$("$PY" -c 'import secrets;print(secrets.token_urlsafe(24))')"
PIDS=(); trap 'kill "${PIDS[@]}" 2>/dev/null || true; rm -rf "$DIR"' EXIT; trap 'exit 0' INT TERM

"$PY" - "$DIR/demo.yaml" <<'PYEOF'
import sys, yaml
c = yaml.safe_load(open("config/example.yaml"))
c["allow_policy_override"] = False
c["rollout"] = {"mode": "split", "split_pct": 50, "control_policy": "geo_round_robin"}
c["pilot"] = {"customer": "Demo GPU cloud (simulated servers)", "metric": "ttft_p95",
              "target_improvement_pct": 20, "min_requests": 1000}
yaml.safe_dump(c, open(sys.argv[1], "w"), sort_keys=False)
PYEOF

i=9001
for s in lon-1:london lon-2:london va-1:virginia va-2:virginia; do
  "$PY" -m humboldt.mock --name "${s%%:*}" --site "${s##*:}" --port $i --time-scale "$TS" & PIDS+=($!); i=$((i+1))
done
"$PY" -m humboldt.gateway --config "$DIR/demo.yaml" --port 8000 --time-scale "$TS" & PIDS+=($!)
for _ in $(seq 1 50); do curl -sf localhost:8000/healthz >/dev/null && break; sleep 0.2; done

if [ -f data/copilot_hour.json ]; then
  echo "  Traffic: real GitHub Copilot agent sessions"; T=(--trace copilot --load "$LOAD")
else
  echo "  Traffic: synthetic agents (run scripts/fetch_traces.py for the real Copilot trace)"; T=(--mix agent --rate 0.5)
fi
n=0
while true; do
  "$PY" -m bench.live --policies gateway "${T[@]}" --window $((n % 2)) --seed $((11 + n)) --time-scale "$TS" \
    --duration 900 --stop-after 900 --out "$DIR/live.json" >/dev/null & PIDS+=($!)
  wait $! || true
  n=$((n+1))
done
