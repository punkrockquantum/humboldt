# Data sources

All the real data Humboldt uses: what it is, its licence, and where it is used. It also lists sources that were looked at and held back. Checked December 2026.

## Real traffic traces (for the evidence)

| Source | What it is | Licence | Used for | How to get it |
|---|---|---|---|---|
| [GitHub Copilot coding-agent trace](https://github.com/Azure/AzurePublicDataset), June 2026 | Per-call timing and token counts from production coding agents | CC BY 4.0 | Main evidence, examples, console replay | Ships in `humboldt/data/` (busiest hour, numbers only) |
| [Mooncake / Kimi traces](https://github.com/kvcache-ai/Mooncake) (FAST '25) | Conversation, tool-agent and synthetic traces with 512-token prefix block hashes | Apache 2.0 | Chat and tool evidence, examples | Ships in `humboldt/data/`; synthetic trace from `scripts/fetch_traces.py` |
| [Azure LLM inference trace 2024](https://github.com/Azure/AzurePublicDataset) | A week of request arrivals, code and conversation | CC BY 4.0 | Daily load shape (peak to mean) | `scripts/fetch_traces.py` |
| [FreeInference agentic trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) (Harvard) | Real agent sessions with sub-agents, time to first token, prompt, completion and cached tokens, and 16-token block IDs | CC BY 4.0 | Loader built (`traces.freeinference`) | `scripts/fetch_traces.py --hf` |
| [LMCache agentic traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) | Multi-turn agent conversations with full text, gaps between calls and output lengths | CC BY 4.0 | Loader built (`traces.lmcache_agentic`); can drive real GPUs with real text | `scripts/fetch_traces.py --hf` |

The two Hugging Face loaders are tested on sample rows in the documented formats. huggingface.co could not be reached from the environment this was built in, so the FreeInference and LMCache figures are not yet in `results/EVIDENCE.md`. Run `--hf` on any machine with internet access to add them.

## Live feeds (Market page; refreshed on a timer, off by default)

| Source | What it gives | Key | Terms | Used for |
|---|---|---|---|---|
| [OpenRouter endpoint stats](https://openrouter.ai/docs/api-reference/endpoints/list-endpoints) | Per-provider latency (p50 to p99), throughput, uptime and price over the last 30 minutes | OpenRouter key needed for latency | OpenRouter terms | Routing: sets the expected first-token time for API connectors; Market table |
| [Shadeform instance types](https://docs.shadeform.ai/) | On-demand GPU offers across clouds: price, GPU type, region, availability | Not needed to list | Shadeform terms | Cheapest GPU of each type; Market table |
| [UK Carbon Intensity API](https://carbonintensity.org.uk/) (National Energy System Operator) | Regional grid carbon intensity, now and forecast | None | CC BY 4.0 | Market table; input for power-aware placement later |

The gateway sends nothing about your traffic to these services (see [TRUST.md](TRUST.md)).

## Published benchmarks (for calibration)

| Source | Used for |
|---|---|
| [NVIDIA TensorRT-LLM performance overview](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html) | Fitting the GPU model (H100, Llama 3.1 8B FP8); 9% mean error |
| [llm-d / Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension) (Apache 2.0) | The llm-d baseline's scoring rules, ported from source |

## Looked at and held back

| Source | Why not |
|---|---|
| [Swiss AI serving trace](https://huggingface.co/datasets/eth-easl/swissai-serving-trace) (ETH) | Licence marked "other" with no terms stated. Can be added once the authors confirm reuse is allowed. |
| ST-TraceWeaver (NYC) | No licence published yet. |
| [2026 prefix-cache traces](https://huggingface.co/datasets/harvardMadsys/2026_prefixcache) (Harvard) | CC BY 4.0, but in a custom compressed format with no published reader. The FreeInference trace from the same group covers the same ground. |
| [getdeploying.com GPU prices](https://getdeploying.com/) | Paid API ($499 a month) and does not allow redistribution. Shadeform's free listing covers most of the same clouds. |
