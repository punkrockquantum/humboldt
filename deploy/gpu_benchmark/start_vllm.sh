#!/usr/bin/env bash
# Start one vLLM server with prefix caching on a rented GPU machine (one per GPU).
#   HF_TOKEN=... ./start_vllm.sh [model] [port]
# Llama models need a Hugging Face token with the licence accepted.
set -euo pipefail
MODEL="${1:-meta-llama/Llama-3.1-8B-Instruct}"
PORT="${2:-8000}"
docker run -d --gpus all --ipc=host -p "${PORT}:8000" \
  -e HUGGING_FACE_HUB_TOKEN="${HF_TOKEN:?set HF_TOKEN}" \
  --name "vllm-${PORT}" vllm/vllm-openai:latest \
  --model "${MODEL}" --enable-prefix-caching --enable-prompt-tokens-details --quantization fp8 \
  --max-num-seqs 256 --max-num-batched-tokens 2048
echo "vLLM starting on port ${PORT}; check: curl localhost:${PORT}/v1/models"
