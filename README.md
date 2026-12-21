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

**At fleet scale, against stronger baselines.** 32 H100s across London and Virginia at busy-hour load (about 100 requests a second, identical arrivals), vLLM prefix caching on every GPU, means over five traffic samples:

| | Typical: nearest site, least loaded | Cache-aware, nearest site only (llm-d / Dynamo style) | Humboldt |
|---|---|---|---|
| p95 time to first token | 3.45 s | 0.62 s | **0.49 s** |
| p99 time to first token | 4.57 s | 1.03 s | **0.88 s** |
| Prompt tokens rebuilt | 56% | 11% | 11% |
| New conversations a second before requests queue | 17 | 19 | **24** |
| p99 with 70% of callers in London | 12.0 s | 6.4 s | **0.95 s** |

**With engine-side memory tiers** (LMCache-style CPU memory, a store shared across each site, chunk reuse), every router improves inside a site, and Humboldt's added value is across sites: p99 0.51 s against about 5.4 s under uneven demand, and queue-free at 26 new conversations a second where in-site routers queue at 22. Humboldt prices these tiers when you set them per connector and per site. Details: [`results/TIERS_TEST.md`](results/TIERS_TEST.md).

Against typical load balancing the gain is large. Against open-source cache-aware routing within one site it is mostly a capacity gain (+26%) from using other sites, and it is largest when demand is uneven between sites. Full results, sensitivity tests and where Humboldt does worse: [`results/PRESSURE_TEST.md`](results/PRESSURE_TEST.md). The console's opening comparison replays this simulation (`python -m humboldt.showcase`).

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

## The console

The gateway serves a web console at `/ui`:

- **Fleet:** opens with a side-by-side replay of a busy hour on 32 GPUs, typical routing against Humboldt. Below it, a live map of where requests go, from caller regions to servers, with time to first token, cache reuse, router overhead and the pilot comparison.
- **Connectors:** add an inference endpoint (your own vLLM or SGLang server, a Hyperstack or Shadeform machine, or a provider API such as Together, Fireworks or Groq). Test the connection to list the models it serves, then pick the GPU, model and site from dropdowns. Routing figures are estimated from the GPU and model, and you can edit them.
- **Routing:** choose the policy, latency target, spread versus stickiness, default region, pilot split and network distances.
- **Decisions:** the latest routing decisions and the reason for each.
- **Settings:** API keys, and your password.

**First sign-in.** On first start the gateway prints a one-time setup code in its log:

```
  Humboldt console: open /ui and create the admin account with setup code 1234-5678
```

Open `/ui`, enter the code, and choose a username and password (10 characters or more). To reset a forgotten password on the server: `python -m humboldt.auth --config config/example.yaml`.

**Security.** Passwords are hashed with PBKDF2-SHA256. Sessions use HttpOnly, SameSite=Strict cookies and expire after 12 hours of inactivity. Repeated failed sign-ins are slowed down. API keys are kept in a file beside the config that only the gateway's user can read (`.<config>.secrets.json`, mode 0600), never in the YAML, and the console only ever shows their last four characters. Put the gateway behind HTTPS before exposing it beyond your network. Two-factor sign-in, multiple users, and encrypting keys at rest are not built yet.

Scripts can reach the admin endpoints with the `X-Humboldt-Admin` header, if `admin_token_env` names an environment variable holding a token.

If you open `humboldt/ui/index.html` directly with no gateway behind it, the console runs on demo data.

The inference endpoint `/v1/chat/completions` does not check client API keys yet. Keep it on a private network, or put it behind your existing API gateway.

## Use it in front of real servers

Add connectors in the console, or edit `config/example.yaml` so each backend points at an OpenAI-compatible endpoint (vLLM, SGLang, TGI, or a provider API). Then:

```bash
humboldt-gateway --config config/example.yaml --port 8000
```

Point clients at `http://gateway:8000/v1`. Optional request headers:

| Header | Purpose |
|---|---|
| `X-Session-Id` | stable conversation identity (otherwise derived from the prompt prefix) |
| `X-Client-Region` | where the caller is (otherwise `default_region`) |
| `X-Humboldt-Policy` | force a policy for benchmarking (needs `allow_policy_override: true`) |

Open endpoints: `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, `/healthz`. Signed-in endpoints: `/humboldt/stats`, `/humboldt/decisions`, `/humboldt/connectors`, `/humboldt/routing`, `/humboldt/credentials`, `/humboldt/reset`.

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
humboldt/auth.py       console sign-in, sessions, password reset
humboldt/catalog.py    GPUs, models, providers, and first estimates of routing figures
humboldt/showcase.py   fleet-scale replay data for the console's comparison
humboldt/kvtiers.py    KV tiers beyond GPU memory (CPU, site store, chunk reuse) and their cost
humboldt/ui/           the console (built from ui_src/ by scripts/build_ui.py)
bench/run_sim.py       simulation benchmark: workloads, capacity sweep, spillover
bench/live.py          replays a workload through a running gateway
bench/pressure_test.py stronger baselines, seeds, sensitivity, capacity
bench/tiers_test.py    Humboldt combined with engine-side KV tiers
```

See [`docs/OPEN_CORE.md`](docs/OPEN_CORE.md) for what is open and what is commercial.

## Licence

Apache 2.0.
