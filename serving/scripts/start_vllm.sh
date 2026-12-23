#!/usr/bin/env bash
# =============================================================================
# vLLM Entrypoint Script (Casper Fine-Tuned Model + PagedAttention KV Cache)
# =============================================================================
set -euo pipefail

RESOLVED_MODEL_PATH="${MODEL_PATH:-/models/finetuned/casper-qwen3-0.6b-6ep}"
RESOLVED_SERVED_NAME="${SERVED_MODEL_NAME:-casper-0.6b}"

if [[ ! -d "${RESOLVED_MODEL_PATH}" || ! -f "${RESOLVED_MODEL_PATH}/config.json" ]]; then
    echo "ERROR: Fine-tuned model directory or config.json not found at '${RESOLVED_MODEL_PATH}'." >&2
    echo "Run finetuning export first so /models/finetuned/casper-qwen3-0.6b-v1 exists." >&2
    exit 1
fi

# Ensure libcuda.so linker symlink exists for Triton runtime compilation
if [[ ! -e /usr/lib/x86_64-linux-gnu/libcuda.so ]]; then
    LIBCUDA_PATH="$(ldconfig -p | awk '/libcuda\.so\.1/ {print $NF; exit}')"
    if [[ -n "${LIBCUDA_PATH}" ]]; then
        ln -sf "${LIBCUDA_PATH}" /usr/lib/x86_64-linux-gnu/libcuda.so
        ldconfig
    fi
fi

API_HOST="${VLLM_HOST:-0.0.0.0}"
API_PORT="${PORT:-${VLLM_PORT:-8000}}"
unset VLLM_PORT VLLM_HOST VLLM_BASE_URL

# Export HF_TOKEN / HF_ENDPOINT only when non-empty so vLLM/transformers can use them
if [[ -z "${HF_TOKEN:-}" ]]; then unset HF_TOKEN; fi
if [[ -z "${HF_ENDPOINT:-}" ]]; then unset HF_ENDPOINT; fi

ARGS=(
    "${RESOLVED_MODEL_PATH}"
    "--host" "${API_HOST}"
    "--port" "${API_PORT}"
    "--served-model-name" "${RESOLVED_SERVED_NAME}"
    "--dtype" "${DTYPE:-auto}"
    "--block-size" "${KV_BLOCK_SIZE:-16}"
    "--kv-cache-dtype" "${KV_CACHE_DTYPE:-auto}"
    "--gpu-memory-utilization" "${GPU_MEMORY_UTILIZATION:-0.75}"
    "--max-num-seqs" "${MAX_NUM_SEQS:-16}"
    "--max-num-batched-tokens" "${MAX_NUM_BATCHED_TOKENS:-2048}"
    "--max-model-len" "${MAX_MODEL_LEN:-4096}"
)

if [[ "${ENABLE_PREFIX_CACHING:-true}" == "true" ]]; then
    ARGS+=("--enable-prefix-caching")
fi

if [[ "${ENABLE_CHUNKED_PREFILL:-true}" == "true" ]]; then
    ARGS+=("--enable-chunked-prefill")
fi

echo "Starting Casper vLLM OpenAI server..."
echo "Model: ${RESOLVED_MODEL_PATH}"
echo "Served Name: ${RESOLVED_SERVED_NAME}"
echo "KV Cache: block_size=${KV_BLOCK_SIZE:-16}, dtype=${KV_CACHE_DTYPE:-auto}, gpu_util=${GPU_MEMORY_UTILIZATION:-0.75}"

exec vllm serve "${ARGS[@]}"
