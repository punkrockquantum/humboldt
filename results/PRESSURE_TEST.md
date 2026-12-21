# Pressure test of the fleet-scale claims

`python -m bench.pressure_test` regenerates `results/pressure_test.json`.

Setup: 32 H100 80GB GPUs serving Llama 3.1 8B (16 in London, 16 in Virginia), vLLM-style prefix caching on every GPU, callers in London (40%), Frankfurt (25%) and Virginia (35%), 18 new conversations a second (about 100 requests a second), mixed traffic: 45% multi-turn chat, 25% agent loops, 20% RAG, 10% one-off questions. Every policy gets identical arrivals.

## 1. Repeated over five traffic samples

| Policy | p50 | p95 | p99 | p99.9 | Prompt rebuilt | Within 2 s |
|---|---|---|---|---|---|---|
| Typical: nearest site, least loaded | 0.79 s | 3.45 s (3.06–3.74) | 4.57 s (4.02–4.94) | 5.60 s | 56% | 79% (73–86%) |
| Sticky sessions | 0.22 s | 1.91 s (0.78–2.61) | 3.38 s (2.07–4.02) | 4.67 s | 24% | 95% |
| Cache-aware, nearest site only (llm-d / Dynamo style) | 0.14 s | 0.62 s (0.52–0.74) | 1.03 s (0.92–1.16) | 1.45 s | 11% | 100% |
| **Humboldt** | 0.15 s | **0.55 s** (0.49–0.66) | **0.94 s** (0.85–1.06) | 1.37 s | 11% | 100% |

## 2. Capacity: busiest load before requests queue (p95 wait for a GPU ≤ 0.5 s, 3 seeds, 1-step grid)

| Typical | Sticky sessions | Cache-aware, nearest site | Humboldt |
|---|---|---|---|
| 17 | 17 | 19 | **24** new conversations a second |

Humboldt holds 41% more than typical routing and 26% more than cache-aware routing confined to one site, because it can send work to the other site's spare GPUs.

## 3. Sensitivity (p95 / p99 / share of prompt rebuilt; typical | cache-aware nearest site | Humboldt)

| Variant | Typical | Cache-aware local | Humboldt |
|---|---|---|---|
| Base | 3.40 / 4.48 s / 56% | 0.63 / 1.04 s / 11% | 0.52 / 0.89 s / 11% |
| Prefill half as fast | 8.13 / 10.75 s | 1.27 / 1.79 s | 1.26 / 1.81 s |
| Prefill 2x faster | 1.50 / 1.98 s | 0.30 / 0.59 s | 0.26 / 0.48 s |
| Prefill 4x faster | 0.73 / 0.98 s | 0.14 / 0.32 s | 0.16 / 0.23 s |
| Cache a quarter the size | 4.01 / 5.25 s / 68% | 3.54 / 4.69 s / 49% | 3.08 / 3.92 s / 50% |
| Cache 4x larger | 2.81 / 3.89 s | 0.62 / 1.04 s | 0.53 / 0.93 s |
| Decode 2x faster | 2.96 / 3.89 s | **0.40 / 0.49 s** | 0.49 / 0.72 s |
| Chat only | 0.53 / 0.66 s | 0.21 / 0.37 s | 0.19 / 0.27 s |
| Agent loops only (fleet overloaded) | 18.4 / 19.8 s | 16.7 / 18.4 s | 8.9 / 10.4 s |
| RAG only | 0.98 / 1.26 s | 0.06 / 0.18 s | 0.13 / 0.21 s |
| One-off questions only (control) | 0.13 / 0.14 s | 0.13 / 0.14 s | 0.13 / 0.15 s |
| 70% of callers in London | 10.5 / 12.0 s | 5.51 / 6.36 s | **0.55 / 0.99 s** |

## What holds and what doesn't

- **Against typical load balancing the gain is large and consistent** across seeds: p99 about 4.6 s to 0.9 s, 41% more capacity.
- **Against open-source cache-aware routing within one site, the latency gain is small** (p99 about 9% lower). Most of the benefit comes from cache-aware routing as such, which llm-d, NVIDIA Dynamo and the SGLang router already offer within a cluster.
- **Humboldt's distinct value is across sites**: 26% more capacity than cache-aware routing confined to one site, and a very large gain when demand is uneven between sites (p99 6.4 s to 1.0 s with 70% of callers in London).
- **Gains shrink** on much faster prefill, on GPUs with little memory left for cached context (larger models), and vanish for one-off questions.
- **In two variants Humboldt is slightly worse than local cache-aware routing** (2x faster decode; RAG only): it sometimes moves work across sites when staying put was better. The cost model needs tuning there.

## Limits of the model

- Each GPU is modelled as 16 independent slots. Real GPUs share compute across concurrent prefills, so under heavy load the real cost of rebuilding context is likely higher than modelled.
- The cache ignores memory held by requests in flight, which in reality shrinks room for cached context (see the quarter-size cache row).
- GPU speeds are estimates from published specifications, not measurements.
- The live gateway test used mock servers built on the same timing model, so it checks the software, not the model. Real GPUs are the next step.

## Why p95 and p99

p95 is the usual latency target and what most provider dashboards quote. p99 matters more for enterprise traffic and agents: a task making 20 model calls meets at least one p99-slow call about 18% of the time. Both are reported.
