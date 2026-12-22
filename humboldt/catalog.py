"""Catalogue of GPUs, models and providers used by the console.

Routing needs four numbers per backend: concurrent slots, prefill speed, decode
speed and KV-cache capacity. The console derives first estimates from the GPU and
model chosen; operators can override them, and the router refines its view from
live measurements.

The estimates are deliberately simple and conservative. They are a starting
point, not a benchmark.
"""
from __future__ import annotations

import math

# memory GB, dense BF16 TFLOPS, memory bandwidth TB/s
GPUS = {
    "H100-80G":  {"label": "NVIDIA H100 80GB",  "mem_gb": 80,  "tflops": 989,  "bw_tbs": 3.35},
    "H200-141G": {"label": "NVIDIA H200 141GB", "mem_gb": 141, "tflops": 989,  "bw_tbs": 4.8},
    "B200-192G": {"label": "NVIDIA B200 192GB", "mem_gb": 192, "tflops": 2250, "bw_tbs": 8.0},
    "A100-80G":  {"label": "NVIDIA A100 80GB",  "mem_gb": 80,  "tflops": 312,  "bw_tbs": 2.0},
    "L40S-48G":  {"label": "NVIDIA L40S 48GB",  "mem_gb": 48,  "tflops": 362,  "bw_tbs": 0.86},
    "MI300X":    {"label": "AMD MI300X 192GB",  "mem_gb": 192, "tflops": 1307, "bw_tbs": 5.3},
    "api":       {"label": "Managed API (no GPU detail)", "mem_gb": 0, "tflops": 0, "bw_tbs": 0},
}

# params B, BF16 weights GB, KV-cache bytes per token (BF16)
MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct":  {"label": "Llama 3.1 8B Instruct",  "params_b": 8,  "weights_gb": 16,  "kv_bytes": 131072},
    "meta-llama/Llama-3.3-70B-Instruct": {"label": "Llama 3.3 70B Instruct", "params_b": 70, "weights_gb": 141, "kv_bytes": 327680},
    "Qwen/Qwen2.5-7B-Instruct":          {"label": "Qwen2.5 7B Instruct",    "params_b": 7,  "weights_gb": 15,  "kv_bytes": 57344},
    "Qwen/Qwen2.5-72B-Instruct":         {"label": "Qwen2.5 72B Instruct",   "params_b": 72, "weights_gb": 145, "kv_bytes": 327680},
    "mistralai/Mistral-7B-Instruct-v0.3": {"label": "Mistral 7B Instruct",   "params_b": 7,  "weights_gb": 14.5, "kv_bytes": 131072},
    "mistralai/Mixtral-8x7B-Instruct-v0.1": {"label": "Mixtral 8x7B Instruct", "params_b": 13, "weights_gb": 93, "kv_bytes": 131072},
}

# url is the base the gateway appends /v1/chat/completions to
PROVIDERS = {
    "vllm":      {"label": "vLLM server",            "url": "", "kind": "self-hosted", "hint": "Your server's address, e.g. http://10.0.0.5:8000"},
    "sglang":    {"label": "SGLang server",          "url": "", "kind": "self-hosted", "hint": "Your server's address, e.g. http://10.0.0.5:30000"},
    "hyperstack": {"label": "Hyperstack VM running vLLM", "url": "", "kind": "self-hosted", "hint": "Address of the inference server on your Hyperstack VM"},
    "shadeform": {"label": "Shadeform instance running vLLM", "url": "", "kind": "self-hosted", "hint": "Address of the inference server on your Shadeform instance"},
    "together":  {"label": "Together AI",            "url": "https://api.together.xyz", "kind": "api"},
    "fireworks": {"label": "Fireworks AI",           "url": "https://api.fireworks.ai/inference", "kind": "api"},
    "groq":      {"label": "Groq",                   "url": "https://api.groq.com/openai", "kind": "api"},
    "openai":    {"label": "OpenAI",                 "url": "https://api.openai.com", "kind": "api"},
    "custom":    {"label": "Any OpenAI-compatible endpoint", "url": "", "kind": "api", "hint": "Base address without /v1"},
}

POLICY_INFO = {
    "humboldt": "Sends each request where it will start answering soonest: warm context, load and network distance together.",
    "geo_least_loaded": "Nearest site, then the server with the fewest requests in flight. A common set-up.",
    "geo_round_robin": "Nearest site, then takes turns within it. The simplest set-up.",
    "llmd": "The default scoring of the open-source llm-d scheduler, run within the nearest site. For comparison.",
    "least_loaded": "Whichever server has the fewest requests in flight, anywhere.",
    "round_robin": "Takes turns across every server.",
}


def gpus_per_replica(gpu: str, model: str) -> int:
    g, m = GPUS[gpu], MODELS.get(model)
    if not m or not g["mem_gb"]:
        return 1
    return max(1, 2 ** math.ceil(math.log2(math.ceil(m["weights_gb"] * 1.25 / g["mem_gb"]))))


def estimate(gpu: str, model: str, gpu_count: int | None = None) -> dict:
    """First estimates of the four routing numbers for one model replica."""
    g, m = GPUS.get(gpu), MODELS.get(model)
    if not g or not m or not g["mem_gb"]:
        note = ("General defaults for a managed API. The router refines its view from live timings."
                if g and not g["mem_gb"] else
                "This model isn't in the catalogue, so these are general defaults. Edit them if you have measured numbers.")
        return {"slots": 64, "prefill_tps": 4000.0, "decode_tps": 50.0, "cache_tokens": 200_000,
                "gpu_count": gpu_count or 1, "note": note}
    n = gpu_count or gpus_per_replica(gpu, model)
    free_gb = max(0.0, n * g["mem_gb"] * 0.9 - m["weights_gb"])
    cache_tokens = int(free_gb * 1e9 / m["kv_bytes"])
    slots = 256 if cache_tokens > 200_000 else 64      # vLLM's default is 256 running requests; less when memory is tight
    prefill_total = 0.4 * n * g["tflops"] * 1e12 / (2 * m["params_b"] * 1e9)
    decode = 0.4 * n * g["bw_tbs"] * 1e12 / (m["weights_gb"] * 1e9)
    return {"slots": slots, "prefill_tps": round(prefill_total, -1),
            "decode_tps": round(min(decode, 150.0), 1), "cache_tokens": cache_tokens, "gpu_count": n,
            "note": "Estimated from GPU and model. Edit if you have measured numbers."}


def catalog() -> dict:
    return {
        "gpus": [{"id": k, **v} for k, v in GPUS.items()],
        "models": [{"id": k, **v} for k, v in MODELS.items()],
        "providers": [{"id": k, **v} for k, v in PROVIDERS.items()],
        "policies": [{"id": k, "description": v} for k, v in POLICY_INFO.items()],
    }
