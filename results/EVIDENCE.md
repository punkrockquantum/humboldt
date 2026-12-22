# Evidence: Humboldt on real traffic, calibrated GPUs and real baselines

Everything here is reproducible from a fresh install. The traces ship with the package, so there is nothing to download:

```bash
python -m bench.real_eval              # the tables below: replays the real traces through every router
python -m bench.holdout                # the unseen-conversations table
python -m humboldt.examples build      # the 195 examples in the console
python scripts/calibrate_engine.py     # fits the GPU model to NVIDIA's published numbers
python -m bench.load_test              # gateway overhead under load
python scripts/check_claims.py         # checks every figure in this file and the README against the result files
```

`bench.real_eval` skips runs already in `real_eval_raw.jsonl`; delete that file to start again.

## What each claim rests on

| Ingredient | Source | Status |
|---|---|---|
| Agent traffic | GitHub Copilot coding-agent trace, 1 June 2026, busiest hour (11:00 UTC): 2,993 sessions, 96,506 model calls. Azure Public Dataset, CC-BY 4.0 | Real |
| Chat and tool traffic | Mooncake traces from Moonshot AI's Kimi service (FAST 2025), with real block-level prefix sharing. Apache 2.0 | Real |
| Daily load curve | Azure LLM inference trace, one week, May 2024. CC-BY 4.0 | Real |
| GPU speed | Step-level vLLM-style model fitted to NVIDIA's published H100 throughput for Llama 3.1 8B FP8: 9% mean error over 9 published points (`calibration.json`) | Calibrated model |
| llm-d baseline | Default scheduler ported from the Gateway API Inference Extension v1.0.0 source: prefix 3, queue 2, KV usage 2, no-hit LRU 2 | Ported from source |
| Humboldt settings | First version fixed on synthetic traffic. Two terms added on 21 December 2026, tuned on Copilot minutes 30-60; scored below on minutes 0-30 and on Mooncake. File hash in `real_eval.json` | Tuned on separate traffic (see "What changed") |
| Where callers are | Not in any trace. Assigned by fixed hash: London 40%, Frankfurt 25%, Virginia 35% (balanced) or 70/20/10 (uneven) | Assumption |
| Real GPUs | Not yet. Kit in `deploy/gpu_benchmark/` | Pending |

## Results: 8 H100s, 4 in London and 4 in Virginia

Time to first token, p95 / p99 in seconds, averaged over two separate windows of each trace.

| Traffic | Typical (nearest site, least loaded) | llm-d (default, per site) | Humboldt |
|---|---|---|---|
| Copilot agents, balanced callers | 1.29 / 2.99 | 0.32 / 1.81 | **0.30 / 1.68** |
| Copilot agents, 70% of callers in London | 2.14 / 4.58 | 1.18 / 3.51 | **0.46 / 1.92** |
| Same, EU callers kept in EU sites | 2.14 / 4.58 | 1.18 / 3.51 | **0.94 / 2.98** |
| Mooncake chat, balanced | 1.14 / 1.93 | 1.85 / 2.99 | **0.67 / 1.39** |
| Mooncake chat, uneven | 1.70 / 2.60 | 2.66 / 4.07 | **0.68 / 1.43** |
| Mooncake tools, balanced | 0.71 / 1.44 | 1.00 / 1.86 | **0.45 / 1.03** |
| Mooncake tools, uneven | 0.94 / 1.78 | 1.52 / 2.55 | **0.44 / 1.02** |

Share of prompt tokens served from cache on the Copilot agents: typical 79%, llm-d 93%, Humboldt 92%. In production, Copilot served 84% from cache in this hour, so the model sits in a realistic range.

### Whole conversations

Time to first token is only part of what an agent waits for: on the Copilot agents about 85% of model time is generation. Generation slows down for everyone on a GPU while it reads someone else's prompt. Total model time per conversation (waiting plus generating, excluding tool and thinking gaps), in seconds:

| Traffic | Typical | llm-d | Humboldt |
|---|---|---|---|
| Copilot agents, balanced callers | 64.9 | 61.1 | **59.1** |
| Copilot agents, 70% of callers in London | 97.5 | 82.8 | **63.3** |
| Same, EU callers kept in EU sites | 97.5 | 82.8 | **76.2** |
| Copilot agents, balanced, with memory tiers | **57.3** | 59.8 | 58.7 |
| Copilot agents, uneven, with memory tiers | 64.4 | 67.1 | **61.9** |

With engine-side memory tiers nearly all context is reused whichever router is used, so there is little to gain on this measure, and with even demand typical routing is about 2% quicker than Humboldt.

**Unseen conversations.** `python -m bench.holdout` replays 916 Copilot sessions (27,205 calls, the whole hour) that no tuning run used, on 4 H100s. The last column is Humboldt's change in total model time, with a 95% range from resampling conversations.

| Callers | Router | Model time per conversation | p95 / p99 first token | Humboldt against it |
|---|---|---|---|---|
| even | Typical | 79.3 s | 1.43 / 3.29 | 15% lower (13% to 17%) |
| even | llm-d | 76.4 s | 0.97 / 2.80 | 12% lower (10% to 14%) |
| even | Humboldt before this change | 70.1 s | 0.66 / 2.03 | 4% lower (3% to 5%) |
| even | Humboldt | 67.1 s | 0.58 / 1.90 |  |
| uneven | Typical | 193.9 s | 13.24 / 24.56 | 63% lower (61% to 66%) |
| uneven | llm-d | 187.0 s | 12.71 / 24.13 | 62% lower (59% to 64%) |
| uneven | Humboldt before this change | 78.3 s | 0.91 / 2.39 | 9% lower (7% to 11%) |
| uneven | Humboldt | 71.3 s | 0.69 / 2.03 |  |

In the uneven case typical routing and llm-d overload the two London GPUs, because each caller stays in the nearest site. That is why the gap is so large; it is what overload looks like, not a typical gain.

### Capacity

Share of the Copilot peak hour that 8 GPUs carry before the slowest 1% of responses exceed a target (load tested from 20% to 90% in steps of 10%):

| p99 target | Typical | llm-d | Humboldt |
|---|---|---|---|
| 2.5 s | 20% | 50% | **60%** |
| 3.0 s | 40% | 60% | **70%** |

At 70%, p99 is 8.7 s with typical routing, 4.8 s with llm-d and 2.7 s with Humboldt. At 80% it is 15.4 s, 14.5 s and 3.6 s.

**Money.** Fleets are sized for their busiest period, and the Azure week shows the busiest five minutes run 1.8 to 3.2 times the average. So capacity at the peak decides fleet size. For agent traffic like Copilot's, at a 3 s p99 target, Humboldt needs about 14% fewer GPUs than llm-d and about 43% fewer than typical routing. On 1,000 H100s at $2.50 an hour that is about $3.1M a year against llm-d. The load steps are 10% apart, so these are approximate, and they are simulated. These savings hold for traffic with a lot of shared context; the Mooncake traces were not capacity tested.

### With engine-side memory tiers

Each GPU with 4M tokens of CPU memory and each site with a 100M-token shared store (LMCache-style):

| Traffic | Typical | llm-d | Humboldt |
|---|---|---|---|
| Copilot agents, balanced (p95 / p99) | 0.50 / 1.67 | 0.21 / 1.31 | **0.19 / 1.01** |
| Copilot agents, uneven | 0.62 / 1.93 | 0.31 / 1.57 | **0.21 / 1.08** |
| Mooncake chat, balanced | 0.96 / 1.79 | 1.66 / 2.79 | **0.60 / 1.31** |

### Network cost of moving requests between sites

At $0.02 per GB between regions and about 4 bytes per token, cross-site routing cost at most $0.72 per million requests (Copilot, uneven callers, 13% of requests moved). It is negligible.

### Gateway overhead

One Python gateway process on a shared 2-core machine: median 0.5 ms and p99 1.9 ms added per request up to about 200 requests a second with 6,000-token prompts. Beyond that the machine saturated, because the load generator and eight mock servers shared the same two cores, so the gateway's own ceiling is not yet measured (`load_test.json`).

## The example library

195 situations, each run on two stretches of a trace with all three routers (1,170 simulations): traffic (agents, chat, tools), fleet (one site with 4 GPUs; two sites with 4 or 8; three sites with 8), callers (spread out, 70% in one region, the same with EU callers kept in EU sites) and five load levels, plus memory tiers on the larger two-site fleet. Humboldt's settings are the same throughout. "Level" means under 5% apart, or the two stretches disagreed on direction. Data: `humboldt/ui/examples.json`; every run: `examples_raw.jsonl`.

| Humboldt against | Measure | Ahead | Level | Behind |
|---|---|---|---|---|
| Typical routing | p99 first token | 183 | 3 | 9 |
| Typical routing | Total model time | 172 | 23 | 0 |
| llm-d | p99 first token | 177 | 8 | 10 |
| llm-d | Total model time | 167 | 28 | 0 |

**Where it is behind.** Chat with 70% of callers in one region and EU callers kept in EU sites, on two-site fleets at 50% load or more: the only permitted EU site is overloaded, routing cannot fix that, and Humboldt's slowest 1% wait longer than under the other routers, although total model time is no worse. Also one site with 4 GPUs and agent traffic at 20% and 80% load, where llm-d's p99 is slightly better.

**Reading the wins.** They include situations where the other routers overload one site while another has room. Those gaps are very large and mean "keeps up" against "does not"; the console says so on each one.

## What this shows

- **Against typical load balancing**, Humboldt is much better on agent traffic: p99 35% to 58% lower, and roughly 75% more capacity at a 3 s target.
- **Against llm-d with even demand and spare capacity, it is slightly ahead:** p99 7% lower, model time per conversation 3% lower. Most of the gain comes from cache-aware routing, which llm-d also does inside a site.
- **Humboldt's main advantage is when demand is lopsided or heavy:** with 70% of callers in one region, p99 is 45% lower than llm-d and conversations take 24% less model time. With EU data-residency rules that falls to 15% and 8%.
- **On traffic that shares little context** (Mooncake), it gains by spreading bursts of new prompts: p99 28% to 45% lower than typical routing.
- **llm-d's default weights do worse than typical routing on the Mooncake traces.** That is a property of the defaults, and llm-d's documentation recommends tuning. A tuned llm-d would likely close some of the gap.

## What changed on 21 December 2026

Two terms were added to Humboldt's score:

1. **Delay caused to others.** Reading a new prompt slows every request generating on that GPU, so the score adds prompt-reading time multiplied by requests in flight. It is charged at face value (weight 1).
2. **Cold-start spreading.** Conversations with little cached anywhere lean, by up to 0.05 s, to the server that least recently took one. llm-d's no-hit scorer applies the same idea within a site.

They were chosen from roughly 25 variants and settings on Copilot minutes 30-60. The second term alone had already been scored once on the traffic in the tables above before the pair was chosen, so those tables are not strictly unseen; the 30% holdout is. The previous version's results are in `real_eval_v1.json`. The baselines' figures are identical in both files.

**The simulated router now sees only what a real gateway can.** Until this change it was given each engine's exact remaining prompt work, which no real engine reports. It now keeps its own estimate, as the live gateway does: the tokens it believed uncached, from the moment it sends a request until the first token returns. Agent results moved by a few percent either way; chat and tool results improved, because work already sent but not yet arrived is now counted.

## Limits that remain

1. **No real-GPU measurement yet.** The GPU model matches NVIDIA's published throughput within 9% on average, but latency under mixed traffic has not been checked against real servers. `deploy/gpu_benchmark/` runs the same traces on rented GPUs and compares measured with simulated results.
2. **Caller locations are assumed**, and the cross-site results depend on them.
3. **One model size.** Copilot used frontier models with prompts of 56,000 tokens on median; replaying them on an 8B-class model's speed understates absolute latencies.
4. **The router sees engine metrics instantly** in simulation; real metrics are scraped every half second or so.
5. **The first Copilot window includes the start of the hour**, when traffic is still building, so it is lighter than the second.
6. **The gateway is a single process.** Running several needs shared routing state, which is not built.

## Live gateway check (21 December 2026)

The Copilot trace sent as real HTTP requests through the running gateway to four simulated H100 servers (two in London, two in Virginia) running the calibrated GPU model at five times real speed. First 10 minutes of the hour, about 1,040 requests per run at 20% load and 1,500 at 30%, no errors in any run. This tests the gateway software, not real GPUs. Time to first token in seconds; where there were several runs, the range:

| Load | Router | Runs | p95 | p99 |
|---|---|---|---|---|
| 20% | Nearest site, least loaded | 3 | 1.33 to 1.65 | 3.24 to 3.93 |
| 20% | llm-d | 5 | 0.75 to 1.19 | 2.40 to 3.32 |
| 20% | Humboldt | 2 | 0.55 to 0.61 | 2.00 to 2.08 |
| 30% | Nearest site, least loaded | 2 | 2.06 to 2.15 | 4.32 to 4.59 |
| 30% | llm-d | 5 | 1.22 to 1.39 | 3.16 to 4.33 |
| 30% | Humboldt | 4 | 0.75 to 0.95 | 2.28 to 2.67 |

With the gateway fault below fixed, Humboldt was ahead of llm-d in every run at both loads. Six earlier Humboldt runs made with the fault are left out: five had a matching llm-d run, and in three of those Humboldt trailed on p95. Repeat runs of the same router differ, llm-d's the most (p95 0.75 s to 1.19 s at 20% load), and there are few of them, so treat the size of the gap as approximate. The last run of each was repeated on 22 December after the gateway was reorganised. One typical-routing run that day was discarded and repeated: a fault in the simulated server, since fixed, left one reply hanging until it timed out. The simulator gives Humboldt a p95 of about 0.6 s and 0.7 s here; the live figures are somewhat higher, most likely because processing large prompts takes real computer time, which running at five times speed multiplies.

**Correction.** An earlier version of this section said the gateway had been fixed to track queued prompt work. That fix only reached servers edited in the console, not servers loaded from the config file, so it was not active in the live runs published then (`live_copilot_v1.json`: Humboldt 0.88 s against llm-d 0.84 s at 20% load). It is active now, and `test_gateway_sees_a_long_prompt_queued_on_a_server_from_the_config` covers it.

In a 50/50 pilot split both sides share the same GPUs, which narrows the measured gap.
