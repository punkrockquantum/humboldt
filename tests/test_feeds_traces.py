"""Live-feed parsers and Hugging Face trace loaders, on records shaped like the published schemas."""
import json

from humboldt import feeds
from humboldt.traces import freeinference, lmcache_agentic


def test_openrouter_endpoints():
    payload = {"data": {"id": "meta-llama/llama-3.1-8b-instruct", "endpoints": [
        {"provider_name": "Together", "latency_last_30m": {"p50": 310.0, "p75": 400, "p90": 520, "p99": 900},
         "throughput_last_30m": {"p50": 140, "p75": 120, "p90": 90, "p99": 40}, "uptime_last_30m": 99.9,
         "pricing": {"prompt": "0.00000018", "completion": "0.00000018"}, "quantization": "fp8", "context_length": 131072},
        {"provider_name": "Groq", "latency_last_30m": None, "throughput_last_30m": None, "pricing": {}}]}}
    rows = feeds.parse_openrouter("meta-llama/llama-3.1-8b-instruct", payload)
    assert rows[0]["ttft_p50_ms"] == 310.0 and rows[0]["price_prompt_per_mtok"] == 0.18
    assert rows[1]["ttft_p50_ms"] is None          # unauthenticated: latency withheld
    assert feeds.provider_ttft_s({"openrouter": rows}, "together", "meta-llama/Llama-3.1-8B-Instruct") == 0.31


def test_shadeform_prices_per_gpu_hour():
    payload = {"instance_types": [
        {"cloud": "hyperstack", "num_gpus": 8, "hourly_price": 1520, "configuration": {"gpu_type": "H100", "vram_per_gpu_in_gb": 80},
         "availability": [{"region": "canada-1", "display_name": "Canada", "available": True, "rental_type": "on_demand"},
                          {"region": "canada-1", "available": True, "rental_type": "spot"}]},
        {"cloud": "lambda", "num_gpus": 1, "hourly_price": 249, "configuration": {"gpu_type": "H100"},
         "availability": [{"region": "us-east-1", "available": False}]}]}
    rows = feeds.parse_shadeform(payload)
    assert len(rows) == 2 and rows[0]["usd_per_gpu_hour"] == 1.9
    best = feeds.cheapest_by_gpu(rows)
    assert best[0]["cloud"] == "hyperstack"         # the cheaper Lambda offer is unavailable


def test_uk_carbon_regional():
    payload = {"data": [{"from": "2026-12-21T19:00Z", "to": "2026-12-21T19:30Z", "regions": [
        {"shortname": "London", "intensity": {"forecast": 182, "index": "moderate"}}]}]}
    assert feeds.parse_carbon_uk(payload) == [{"region": "London", "gco2_per_kwh": 182, "index": "moderate",
                                               "from": "2026-12-21T19:00Z", "to": "2026-12-21T19:30Z"}]


def test_freeinference_sessions_share_prefixes(tmp_path):
    sub = {"session_id": "sub1", "start_ms": 5000, "requests": [
        {"start_ms": 5000, "end_ms": 6000, "ttft_ms": 400, "provider_tokens": {"prompt": 40, "completion": 5, "cached": 32},
         "block_ids": [1, 2], "tool_calls": []}]}
    sess = {"session_id": "s1", "start_ms": 1000, "requests": [
        {"start_ms": 1000, "end_ms": 2000, "ttft_ms": 300, "provider_tokens": {"prompt": 35, "completion": 10, "cached": 0},
         "block_ids": [1, 2], "tool_calls": [{"name": "task", "subagent": sub}]},
        {"start_ms": 4000, "end_ms": 4500, "ttft_ms": 120, "provider_tokens": {"prompt": 60, "completion": 8, "cached": 32},
         "block_ids": [1, 2, 3], "tool_calls": []}]}
    f = tmp_path / "day.jsonl"
    f.write_text(json.dumps(sess) + "\n")
    sessions, stats = freeinference(f)
    assert stats["sessions"] == 2 and stats["requests"] == 3       # the subagent becomes its own session
    main = next(s for s in sessions if s.sid == "fis1")
    assert [seg[0] for seg in main.turns[1].new_segments[:3]] == ["fi-1", "fi-2", "fi-3"]
    assert main.turns[0].think_s == 2.0                              # gap between end of call 1 and start of call 2
    assert abs(stats["production_cached_share"] - 64 / 135) < 1e-9


def test_lmcache_agentic_grouping():
    rows = [{"session_id": "a", "input": [{"role": "user", "content": "hi"}], "output_length": 5, "pre_gap": 0.0},
            {"session_id": "a", "input": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}],
             "output_length": 7, "pre_gap": 1.5}]
    s = lmcache_agentic(rows)
    assert s[0]["session_id"] == "a" and len(s[0]["calls"]) == 2 and s[0]["calls"][1]["pre_gap"] == 1.5
