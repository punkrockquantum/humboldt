# Humboldt

**Workload-aware routing for AI inference.** Humboldt is an OpenAI-compatible gateway that sends each request to the GPU where it will start answering soonest, weighing three things at once:

1. **Warm context.** How much of the prompt that GPU already holds in its KV cache. Multi-turn chats, agent loops and RAG over shared documents repeat most of their prompt every call. Recomputing it is the biggest hidden cost in inference.
2. **Load.** Queue depth and utilisation, scraped from each server's vLLM-style metrics, so warm GPUs never become hot spots.
3. **Network path.** Round-trip time from the caller's region to each site. A far GPU with the context warm can beat a near one without it, and Humboldt does that sum per request.

When its own GPUs would miss the latency target, it can spill over to partner capacity.

Every routing decision is logged with its reason. Prompt content is never stored, only block hashes and token counts.

## Results

Same hardware for every policy: four GPU servers across London and Virginia, callers in London, Frankfurt and Virginia. Full report: [`results/report.html`](results/report.html).

| | Best baseline | Humboldt |
|---|---|---|
| Max load within a 2 s p95 time-to-first-token target | 1.25 conversations/s | **1.75 conversations/s (+40%)** |
| GPUs needed for the same traffic at the same latency | 100% | **~71%** |
| p95 TTFT, mixed traffic at 1.0 conversations/s | 1.46 s | **0.65 s (−56%)** |
| Prompt tokens served from KV cache | 80% | **89%** |
| Router overhead (live gateway, median) | | **0.6 ms** |

By workload (p95 TTFT at 1.0 conversations/s, best baseline → Humboldt):

| Workload | Best baseline | Humboldt |
|---|---|---|
| Mixed production-like | 1.46 s | 0.65 s |
| Multi-turn chat | 0.44 s | 0.28 s |
| Agent loops ¹ | 7.63 s | 1.06 s |
| RAG over shared documents | 1.61 s | 0.17 s |
| Single-turn unique prompts (control) | 0.20 s | 0.20 s |

¹ At this load, agent traffic pushes the baselines past saturation; Humboldt's lower recompute keeps it below.

The control row matters: when nothing is shared, there is nothing to gain, and Humboldt matches the best baseline instead of making things worse.

**Live check.** The same routing code running as the real gateway in front of four mock vLLM-style servers: p95 TTFT 1.68 s → 0.71 s against the best baseline, cache reuse 82% → 91%.

**Limits.** These numbers come from a model of a fleet, not a customer's fleet. The size of the gain depends on how much context the traffic shares. The baselines have prefix caching switched on, so fleets without it would gain more. Decode speed is modelled as constant per sequence. A pilot replaces all of this with the customer's own traffic.

## Quick start

```bash
pip install -e ".[dev]"

# 1. Simulation benchmark (about 2 minutes) and report
python -m bench.run_sim
python -m humboldt.report            # -> results/report.html

# 2. Live end-to-end demo: four mock GPU servers + gateway + replay through every policy
./deploy/local_demo.sh               # -> results/live_results.json
python -m humboldt.report            # report now includes the live section

# 3. Tests
pytest -q
```

## Use it in front of real servers

Edit `config/example.yaml` so each backend points at an OpenAI-compatible endpoint (vLLM, SGLang, TGI, or a provider API), then:

```bash
humboldt-gateway --config config/example.yaml --port 8000
```

Point clients at `http://gateway:8000/v1`. Optional request headers:

| Header | Purpose |
|---|---|
| `X-Session-Id` | stable conversation identity (otherwise derived from the prompt prefix) |
| `X-Client-Region` | where the caller is (otherwise `default_region`) |
| `X-Humboldt-Policy` | force a policy for benchmarking (needs `allow_policy_override: true`) |

Endpoints: `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, `/humboldt/stats`, `/humboldt/decisions`, `/humboldt/backends`, `/humboldt/reset`, `/healthz`.

Docker: `docker compose -f deploy/docker-compose.yml up --build`.

## Pilot mode: no improvement, no fee

Set `ab_test.enabled: true`. Conversations are split by session between Humboldt and a control policy, so no conversation flips between arms. `/humboldt/stats` reports both arms and the change in p95 TTFT with a bootstrap 95% confidence interval. The gain is measured against a control group running at the same time, not against a historical baseline.

## Layout

```
humboldt/prefix.py     block hashing and LRU prefix index
humboldt/policy.py     routing policies (baselines and Humboldt), shared by sim and gateway
humboldt/sim.py        discrete-event fleet simulator
humboldt/workloads.py  chat, agent, RAG and control workloads
humboldt/gateway.py    OpenAI-compatible router with failover, metrics scraping, A/B mode
humboldt/mock.py       vLLM-style mock server with prefix cache and emulated network distance
humboldt/report.py     HTML benchmark report
bench/run_sim.py       simulation benchmark: workloads, capacity sweep, spillover
bench/live.py          replays a workload through a running gateway
```

See [`docs/OPEN_CORE.md`](docs/OPEN_CORE.md) for what is open and what is commercial.

## Licence

Apache 2.0.
