# Humboldt

**Workload-aware routing for AI inference.** Humboldt is an OpenAI-compatible gateway that sends each request to the GPU where it will start answering soonest, weighing three things at once:

1. **Warm context.** How much of the prompt that GPU already holds in its KV cache. Multi-turn chats, agent loops and RAG over shared documents repeat most of their prompt every call. Recomputing it is the biggest hidden cost in inference.
2. **Load, including the load it adds.** Queue depth, prompt work still waiting, and the delay a new prompt causes to everyone already generating on that GPU. The last part is what makes whole multi-turn conversations faster, not only first tokens.
3. **Network path.** Round-trip time from the caller's region to each site. A far GPU with the context warm can beat a near one without it, and Humboldt does that sum per request.

When its own GPUs would miss the latency target, it can spill over to partner capacity.

Every routing decision is logged with its reason. Prompt content is never stored, only block hashes and token counts.

## Results

On real production traffic (GitHub Copilot's published agent trace, June 2026, and Moonshot AI's Mooncake traces), with a GPU model calibrated to NVIDIA's published H100 numbers and llm-d's default scheduler ported from source as the baseline. 8 H100s across London and Virginia. Full method, sources and limits: [`results/EVIDENCE.md`](results/EVIDENCE.md).

| p99 time to first token | Typical routing | llm-d | Humboldt |
|---|---|---|---|
| Copilot agents, callers spread evenly | 2.99 s | 1.81 s | **1.68 s** |
| Copilot agents, 70% of callers in one region | 4.58 s | 3.51 s | **1.92 s** |
| Same, with EU callers kept in EU sites | 4.58 s | 3.51 s | **2.98 s** |
| Mooncake chat (little shared context) | 1.93 s | 2.99 s | **1.39 s** |

Capacity: 8 GPUs carry 40% (typical), 60% (llm-d) and 70% (Humboldt) of the Copilot peak hour with p99 under 3 s.

Whole conversations: on 916 Copilot sessions kept out of all tuning, total model time per conversation was 12% lower than llm-d (95% range 10% to 14%) and 15% lower than typical routing, with callers spread evenly.

**In short:** much better than typical load balancing on agent traffic, including whole multi-turn conversations; slightly ahead of llm-d's defaults when demand is even, clearly ahead when it is heavy or lopsided across sites; it also helps traffic that shares little context, by spreading bursts of new prompts. These are simulations on real traces. Not yet measured on real GPUs: [`deploy/gpu_benchmark/`](deploy/gpu_benchmark/) runs the same traces on rented hardware and compares with the simulator.

## Quick start

```bash
pip install -e ".[dev]"            # add ,hf for the Hugging Face trace loaders

# 1. Evidence on real traces (downloads ~2 GB once, keeps ~10 MB)
python scripts/fetch_traces.py
python scripts/fetch_traces.py --hf  # optional: FreeInference and LMCache agent traces from Hugging Face
python scripts/calibrate_engine.py   # GPU model against NVIDIA's published numbers
python -m bench.real_eval            # -> results/real_eval.json

# 2. Live end-to-end demo: four mock GPU servers + gateway + replay through every policy
./deploy/local_demo.sh               # -> results/live_results.json
python -m humboldt.report            # report now includes the live section

# 3. Live console demo: simulated H100s, a running pilot split and continuous traffic
./deploy/console_demo.sh             # then open http://localhost:8000/ui with the setup code it prints

# 4. Tests
pytest -q
```

## The console

The gateway serves a web console at `/ui`:

- **Fleet:** opens with a side-by-side replay of a busy hour on 32 GPUs, typical routing against Humboldt. Below it, a live map of where requests go, from caller regions to servers, with time to first token, cache reuse, router overhead and the pilot comparison.
- **Connectors:** add an inference endpoint (your own vLLM or SGLang server, a Hyperstack or Shadeform machine, or a provider API such as Together, Fireworks or Groq). Test the connection to list the models it serves, then pick the GPU, model and site from dropdowns. Routing figures are estimated from the GPU and model, and you can edit them.
- **Routing:** choose the policy, latency target, spread versus stickiness, default region, pilot split and network distances.
- **Decisions:** the latest routing decisions and the reason for each.
- **Pilot:** rollout (shadow, canary, split, full), the safety switch, the agreed success criteria, a live verdict with its 95% range, and a printable pilot report.
- **Market:** live public data: API provider speed and price (OpenRouter), the cheapest available GPU of each type across clouds (Shadeform), and UK grid carbon intensity. Provider speeds feed straight into routing for API connectors.
- **Settings:** API keys, your password, and a live trust summary: what the gateway stores, where data goes and how it is protected.

**First sign-in.** On first start the gateway prints a one-time setup code in its log:

```
  Humboldt console: open /ui and create the admin account with setup code 1234-5678
```

Open `/ui`, enter the code, and choose a username and password (10 characters or more). To reset a forgotten password on the server: `python -m humboldt.auth --config config/example.yaml`.

**Security.** Passwords are hashed with PBKDF2-SHA256. Sessions use HttpOnly, SameSite=Strict cookies and expire after 12 hours of inactivity. Repeated failed sign-ins are slowed down. API keys are kept in a file beside the config that only the gateway's user can read (`.<config>.secrets.json`, mode 0600), never in the YAML, and the console only ever shows their last four characters. Put the gateway behind HTTPS before exposing it beyond your network. Two-factor sign-in, multiple users, and encrypting keys at rest are not built yet.

Scripts can reach the admin endpoints with the `X-Humboldt-Admin` header, if `admin_token_env` names an environment variable holding a token.

If you open `humboldt/ui/index.html` directly with no gateway behind it, the console runs on demo data.

Client API keys on `/v1` are off by default. Set `inference_keys_env: HUMBOLDT_API_KEYS` in the config and put a comma-separated list of keys in that variable; clients then send `Authorization: Bearer <key>`. Otherwise keep the endpoint on a private network.

## Use it in front of real servers

Add connectors in the console, or edit `config/example.yaml` so each backend points at an OpenAI-compatible endpoint (vLLM, SGLang, TGI, or a provider API). Then:

```bash
humboldt-gateway --config config/example.yaml --port 8000
```

Point clients at `http://gateway:8000/v1`. Optional request headers:

| Header | Purpose |
|---|---|
| `X-Session-Id` | stable conversation identity (otherwise derived from the prompt prefix) |
| `X-Workflow-Id` | optional: groups the calls of one task, across several sessions or agents, so a pilot keeps them on one side and can time the whole task |
| `X-Client-Region` | where the caller is (otherwise `default_region`) |
| `X-Humboldt-Policy` | force a policy for benchmarking (needs `allow_policy_override: true`) |

When a workflow ends, `POST /v1/workflows/complete` with the same `X-Workflow-Id` and, if you know it, `{"success": true}`. Humboldt then reports completion times and, if servers have `cost_per_hour` set, fleet cost per successful workflow. It cannot judge success or see dependencies between calls itself, so it reports neither unless told.

Client endpoints: `/v1/chat/completions` (streaming and non-streaming), `/v1/models`, `/healthz`. Signed-in endpoints: `/humboldt/stats`, `/humboldt/decisions`, `/humboldt/connectors`, `/humboldt/routing`, `/humboldt/credentials`, `/humboldt/rollout`, `/humboldt/pilot`, `/humboldt/pilot/report`, `/humboldt/market`, `/humboldt/feeds`, `/humboldt/trust`, `/humboldt/reset`.

Docker: `docker compose -f deploy/docker-compose.yml up --build`.

## Pilot mode: no improvement, no fee

What a customer needs before routing production traffic through something new, built in:

1. **Real numbers on real GPUs.** `deploy/gpu_benchmark/` starts vLLM on rented GPUs, replays the same real traces through every policy, and compares the results with the simulator (`bench/compare_gpu_vs_sim.py`).
2. **A safe way in.** Set the rollout on the Pilot page or under `rollout:` in the config:
   - `shadow`: traffic is routed the current way, and Humboldt records what it would have done;
   - `canary`: a small share of conversations goes through Humboldt;
   - `split`: the agreed measurement share;
   - `full`.
   Conversations are split by session, so none flips between sides. The safety switch hands everything back to the current setup if Humboldt's p95 is worse than allowed or its error rate is too high. **Stop now** does the same by hand, and failed requests are retried on another allowed server.
3. **Success agreed up front.** On the Pilot page, or under `pilot:`, set:
   - the measure (time to first token, mean full response time, or workflow completion time);
   - the improvement needed;
   - the minimum requests;
   - the dates;
   - the fee and the conversion terms.
   The gateway compares Humboldt against the control group running at the same time, gives a verdict (met, not met, undecided) with a bootstrap 95% range, and prints a report at `/humboldt/pilot/report`. [`docs/PILOT_AGREEMENT.md`](docs/PILOT_AGREEMENT.md) is the matching contract schedule.
4. **A trust pack.** [`docs/TRUST.md`](docs/TRUST.md) covers data flow, what is and is not stored, residency, access control and the known gaps. `/humboldt/trust` and Settings show the same facts, read live from the gateway.

The older `ab_test` setting still works when no `rollout` is set.

## Live data

[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) lists every real dataset and live feed Humboldt uses, and the ones held back and why.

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
humboldt/showcase.py   the console's opening replay (real Copilot traffic, calibrated GPUs)
humboldt/engine.py     step-level GPU model, calibrated to NVIDIA's published H100 numbers
humboldt/fleetsim.py   fleet simulator on that GPU model, with residency rules and memory tiers
humboldt/traces.py     Copilot, Mooncake, Azure, FreeInference and LMCache traces converted to replayable traffic
humboldt/rollout.py    shadow, canary, split and full rollout; safety switch; pilot verdict
humboldt/pilot_report.py  printable pilot report
humboldt/feeds.py      live public data: OpenRouter provider stats, Shadeform GPU prices, UK grid carbon
humboldt/workflows.py  optional workflow IDs: completion time and cost per successful workflow
humboldt/kvtiers.py    KV tiers beyond GPU memory (CPU, site store, chunk reuse) and their cost
humboldt/ui/           the console (built from ui_src/ by scripts/build_ui.py)
bench/run_sim.py       simulation benchmark: workloads, capacity sweep, spillover
bench/live.py          replays a workload through a running gateway
bench/pressure_test.py stronger baselines, seeds, sensitivity, capacity
bench/tiers_test.py    Humboldt combined with engine-side KV tiers
bench/real_eval.py     the evaluation on real traces (policy hash recorded)
bench/holdout.py       whole-conversation test on Copilot sessions kept out of all tuning
bench/load_test.py     gateway overhead under load
deploy/gpu_benchmark/  run the same traces on rented GPUs and compare with the simulator
```

See [`docs/OPEN_CORE.md`](docs/OPEN_CORE.md) for what is open and what is commercial.

## Licence

Apache 2.0.
