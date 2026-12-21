# Evidence: Humboldt on real traffic, calibrated GPUs and real baselines

This replaces the earlier synthetic results (`PRESSURE_TEST.md`, `TIERS_TEST.md`, `report.html`), which used invented traffic and an uncalibrated GPU model. Everything here is reproducible:

```bash
python scripts/fetch_traces.py         # downloads the public traces into data/
python scripts/calibrate_engine.py     # fits the GPU model to NVIDIA's published numbers
python -m bench.real_eval              # replays the real traces through every router
python -m bench.load_test              # gateway overhead under load
```

## What each claim rests on

| Ingredient | Source | Status |
|---|---|---|
| Agent traffic | GitHub Copilot coding-agent trace, 1 June 2026, busiest hour (11:00 UTC): 2,993 sessions, 96,506 model calls. Azure Public Dataset, CC-BY 4.0 | Real |
| Chat and tool traffic | Mooncake traces from Moonshot AI's Kimi service (FAST 2025), with real block-level prefix sharing. Apache 2.0 | Real |
| Daily load curve | Azure LLM inference trace, one week, May 2024. CC-BY 4.0 | Real |
| GPU speed | Step-level vLLM-style model fitted to NVIDIA's published H100 throughput for Llama 3.1 8B FP8: 9% mean error over 9 published points (`calibration.json`) | Calibrated model |
| llm-d baseline | Default scheduler ported from the Gateway API Inference Extension v1.0.0 source: prefix 3, queue 2, KV usage 2, no-hit LRU 2 | Ported from source |
| Humboldt settings | Frozen before any real trace was replayed; file hash in `real_eval.json` | Held out |
| Where callers are | Not in any trace. Assigned by fixed hash: London 40%, Frankfurt 25%, Virginia 35% (balanced) or 70/20/10 (uneven) | Assumption |
| Real GPUs | Not yet. Kit in `deploy/gpu_benchmark/` | Pending |

## Results: 8 H100s, 4 in London and 4 in Virginia

Time to first token, p95 / p99 in seconds, averaged over two separate windows of each trace.

| Traffic | Typical (nearest site, least loaded) | llm-d (default, per site) | Humboldt |
|---|---|---|---|
| Copilot agents, balanced callers | 1.29 / 2.99 | **0.32** / 1.81 | 0.36 / **1.75** |
| Copilot agents, 70% of callers in London | 2.14 / 4.58 | 1.18 / 3.51 | **0.75 / 2.64** |
| Same, EU callers kept in EU sites | 2.14 / 4.58 | 1.18 / 3.51 | **1.01 / 2.93** |
| Mooncake chat, balanced | 1.14 / 1.93 | 1.85 / 2.99 | **1.07 / 1.84** |
| Mooncake chat, uneven | **1.70 / 2.60** | 2.66 / 4.07 | 1.71 / 2.81 |
| Mooncake tools, balanced | 0.71 / 1.44 | 1.00 / 1.86 | **0.68 / 1.42** |
| Mooncake tools, uneven | 0.94 / 1.78 | 1.52 / 2.55 | 0.95 / **1.74** |

Share of prompt tokens served from cache on the Copilot agents: typical 79%, llm-d 93%, Humboldt 92%. In production, Copilot served 84% from cache in this hour, so the model sits in a realistic range.

### Capacity

Share of the Copilot peak hour that 8 GPUs carry before the slowest 1% of responses exceed a target (load tested from 20% to 70% in steps of 10%):

| p99 target | Typical | llm-d | Humboldt |
|---|---|---|---|
| 2.5 s | 20% | 50% | **60%** |
| 3.0 s | 40% | 60% | **70% or more** (top of the tested range) |

At 70%, p99 is 8.7 s with typical routing, 4.9 s with llm-d and 2.8 s with Humboldt.

**Money.** Fleets are sized for their busiest period, and the Azure week shows the busiest five minutes run 1.8 to 3.2 times the average. So capacity at the peak decides fleet size. For agent traffic like Copilot's, at a 3 s p99 target, Humboldt needs at least 14% fewer GPUs than llm-d and at least 43% fewer than typical routing. On 1,000 H100s at $2.50 an hour that is at least $3.1M a year against llm-d. These savings hold for traffic with a lot of shared context; on the Mooncake traces they are close to zero.

### With engine-side memory tiers

Each GPU with 4M tokens of CPU memory and each site with a 100M-token shared store (LMCache-style):

| Traffic | Typical | llm-d | Humboldt |
|---|---|---|---|
| Copilot agents, balanced (p95 / p99) | 0.50 / 1.67 | 0.21 / 1.31 | **0.18 / 1.09** |
| Copilot agents, uneven | 0.62 / 1.93 | 0.31 / 1.57 | **0.25 / 1.43** |
| Mooncake chat, balanced | 0.96 / 1.79 | 1.66 / 2.79 | **0.86 / 1.74** |

### Network cost of moving requests between sites

At $0.02 per GB between regions and about 4 bytes per token, cross-site routing cost at most $0.29 per million requests (Copilot, uneven callers, 7% of requests moved). It is negligible.

### Gateway overhead

One Python gateway process on a shared 2-core machine: median 0.5 ms and p99 1.8 ms added per request up to about 210 requests a second with 6,000-token prompts. Beyond that the machine saturated, because the load generator and eight mock servers shared the same two cores, so the gateway's own ceiling is not yet measured (`load_test.json`).

## What this shows

- **Against typical load balancing**, Humboldt is much better on agent traffic: p99 about 40% lower, and roughly 75% more capacity at a 3 s target.
- **Against llm-d with even demand, it is level.** Most of the gain comes from cache-aware routing, which llm-d also does inside a site.
- **Humboldt's own advantage is across sites when demand is lopsided:** p99 25% lower than llm-d (2.64 s against 3.51 s), still 17% lower with EU data-residency rules, and more capacity near saturation.
- **On traffic that shares little context** (the Mooncake chat and tool traces), Humboldt is level with typical routing. There is little to gain, and it does not make things worse.
- **llm-d's default weights do worse than typical routing on the Mooncake traces.** That is a property of the defaults (strong prefix weight, no queue signal while engines admit everything), and llm-d's documentation recommends tuning. A tuned llm-d would likely close that gap.

## Limits that remain

1. **No real-GPU measurement yet.** The GPU model matches NVIDIA's published throughput within 9% on average, but latency under mixed traffic has not been checked against real servers. `deploy/gpu_benchmark/` runs the same traces on rented GPUs and compares measured with simulated results.
2. **Caller locations are assumed**, and the cross-site results depend on them.
3. **One model size.** Copilot used frontier models with prompts of 56,000 tokens on median; replaying them on an 8B-class model's speed understates absolute latencies.
4. **The router sees engine metrics instantly** in simulation; real metrics are scraped every half second or so.
5. **The first Copilot window includes the start of the hour**, when traffic is still building, so it is lighter than the second.
6. **The gateway is a single process.** Running several needs shared routing state, which is not built.

## Live gateway check (21 December 2026)

The same Copilot trace sent as real HTTP requests through the running gateway to four simulated H100 servers (two in London, two in Virginia) that run the calibrated GPU model. One 10-minute window at 20% of peak-hour sessions, about 1,040 requests per policy, no errors. This tests the gateway software, not real GPUs. Raw figures: `live_copilot.json`.

| Policy | Median | p95 | p99 | Context reused |
|---|---|---|---|---|
| Nearest site, take turns | 0.11 s | 1.94 s | 4.58 s | 69% |
| Nearest site, least loaded | 0.10 s | 1.56 s | 3.93 s | 73% |
| llm-d | 0.09 s | 0.84 s | 2.52 s | 84% |
| Humboldt | 0.09 s | 0.88 s | 3.06 s | 84% |

Humboldt is well ahead of typical routing and level with or slightly behind llm-d at this light, balanced load. It is a single run, so small differences should not be read as real. In a 50/50 split both sides share the same GPUs, which narrows the measured gap: after about 1,400 requests per side Humboldt's p95 was 12% lower, with a 95% range of -36% to +37%, so the verdict was "undecided".

This check found and fixed three faults: the gateway did not track queued prompt work, which the simulator had assumed; the safety switch could trip on a handful of conversations; and the pilot verdict treated calls within a conversation as independent. The policy file has changed since the frozen evaluation. Three of its scenarios were re-run for Humboldt and matched the published figures exactly.
