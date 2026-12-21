> **Superseded** by [EVIDENCE.md](EVIDENCE.md), which uses real traces, a GPU model calibrated to published measurements, and llm-d ported from source. Kept for history.

# Humboldt combined with engine-side KV tiers

`python -m bench.tiers_test` regenerates `results/tiers_test.json`. The cross-site figures are in `results/tiers_cross_site.json`.

**Question.** Tools like LMCache (Apache 2.0) keep context beyond GPU memory: in CPU memory, in a store shared by a site's servers, and as document chunks reusable at any position (CacheBlend). They run inside the serving engine, not the router. Does Humboldt still add anything on top, and does it need to know about them?

**Setup.** The same 32 H100s (Llama 3.1 8B, 16 in London, 16 in Virginia), busy-hour load of 18 new conversations a second. Engine profiles: GPU prefix caching only; plus 1.5M tokens of CPU memory per GPU; plus a 50M-token store shared by each site, loaded at about 100 Gb/s; plus chunk reuse.

## p99 time to first token (p95 in brackets), means of two traffic samples

Mixed traffic:

| Engine | Typical | Cache-aware, nearest site | Humboldt, not told about tiers | Humboldt |
|---|---|---|---|---|
| GPU prefix caching | 4.48 s (3.40) | 1.04 s (0.63) | 0.86 s (0.48) | **0.86 s (0.48)** |
| + CPU memory | 3.84 s (2.80) | 1.03 s (0.62) | 0.87 s (0.48) | **0.87 s (0.48)** |
| + shared site store | 0.63 s (0.50) | **0.48 s (0.40)** | 0.80 s (0.46) | **0.48 s (0.40)** |
| + chunk reuse | 0.63 s (0.50) | **0.48 s (0.40)** | 0.80 s (0.46) | **0.48 s (0.40)** |

RAG-heavy traffic (chunks retrieved in varying order):

| Engine | Typical | Cache-aware, nearest site | Humboldt, not told about tiers | Humboldt |
|---|---|---|---|---|
| GPU prefix caching | 3.91 s | 0.83 s | 0.70 s | **0.70 s** |
| + shared site store | 0.64 s | **0.58 s** | 0.68 s | **0.58 s** |
| + chunk reuse | 0.61 s | **0.46 s** | 0.61 s | **0.46 s** |

## Across sites, with every tier switched on

| | Typical | Cache-aware, nearest site | Humboldt |
|---|---|---|---|
| p99 with 70% of callers in London | 5.41 s | 5.47 s | **0.51 s** |
| Highest tested load with no queue (new conversations a second) | 18 (queues at 22) | 18 (queues at 22) | **26** (queues at 30) |

## What this shows

- **A shared site store is the biggest single gain, for every router.** Any GPU in the site can load a conversation's context, so where a request lands inside a site matters much less. Typical routing's p99 falls from 4.5 s to 0.63 s.
- **CPU memory alone adds little at this load**: GPU memory already holds most active context. It matters more with larger models or longer contexts.
- **Chunk reuse helps RAG**: p99 0.58 s to 0.46 s.
- **The router must know about the tiers.** Humboldt without that knowledge does worse (0.80 s against 0.48 s), because it misjudges where context is.
- **Inside one site, with tiers, Humboldt ties a good cache-aware router.** Its added value is across sites: on a coarse grid it stays queue-free at 26 new conversations a second where the others queue at 22 (somewhere between 18% and 67% more capacity, roughly 40% at the midpoints), and p99 about ten times lower when demand is uneven.

**So the stack is complementary.** Engine-side tiers (LMCache, run as-is inside vLLM) fix cache misses within a site. Humboldt routes across sites, providers and paths, which in-site tools don't do.

## Changes to Humboldt made with this test

- The router models CPU-memory and site-store tiers and chunk reuse (`humboldt/kvtiers.py`), set per connector or per site in the console.
- **Fixed:** Humboldt used to send callers to another site to reach a GPU holding a popular document. That left the caller's site cold for that document, so later callers kept crossing the ocean. It now warms the local site for content many conversations share, and crosses sites only to follow a specific conversation or when the local site is busy (above 85% of its slots).
- Load-spreading within a site no longer drives decisions to leave the site; those are made on predicted wait.

## Limits

- Load speeds (about 380k tokens a second from CPU memory, about 95k from the site store) are estimates from published LMCache figures and link speeds, not measurements.
- Chunk reuse assumes about 15% of reused tokens are recomputed, from the CacheBlend paper.
- In the tier model, the router's view of each tier is its own estimate. Reading the engines' actual cache contents (llm-d's "precise" mode uses vLLM KV events) would make it exact. That's a next step.
