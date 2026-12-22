# Traces shipped with Humboldt

So that every example and result can be re-run after `pip install`, with no download.

| File | What it is | Source and licence |
|---|---|---|
| `copilot_hour.json.gz` | Agent sessions starting 11:00-12:00 UTC on 1 June 2026: times, durations and token counts per call. No text. Reduced from the full day by `humboldt.traces.extract_copilot`. | GitHub Copilot coding-agent traces, Microsoft, [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset), CC BY 4.0. Liu et al., "Agentic Coding in the Wild", 2026. |
| `conversation_trace.jsonl.gz`, `toolagent_trace.jsonl.gz` | Request times, lengths and prefix-block ids. No text. Unmodified apart from compression. | [Mooncake](https://github.com/kvcache-ai/Mooncake) FAST'25 release, Moonshot AI, Apache 2.0. Qin et al., "Mooncake", FAST 2025. |
