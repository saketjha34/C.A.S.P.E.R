# =============================================================================
# Casper - Slim, Cloud & Local Compatible vLLM Image
# Base: CUDA 12.4.1 runtime (works on local RTX 4050 & Cloud Run NVIDIA L4)
# Python: 3.11 | vLLM: 0.8.5 (Qwen3 + PagedAttention + Prefix Caching)
# =============================================================================
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Install Python 3.11 and minimal system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        ca-certificates \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3.11-dev \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && apt-get purge -y --auto-remove software-properties-common \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install pinned, CUDA 12.4-compatible vLLM (Qwen3 support) + serving helpers
RUN pip install --no-cache-dir \
        "vllm==0.8.5" \
        "transformers>=4.51.0,<4.53.0" \
        "huggingface_hub>=0.26.0,<1.0.0" \
        "pydantic>=2.9.0,<3.0.0" \
        "pydantic-settings>=2.6.0,<3.0.0" \
        "requests>=2.32.0,<3.0.0"

# Triton compiles cuda_utils at runtime and needs gcc; placed after pip so
# the vllm layer cache is preserved.
RUN apt-get update && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/ /app/scripts/
COPY lib/ /app/lib/

# Normalize Windows CRLF line endings so the shell entrypoint executes cleanly
RUN sed -i 's/\r$//' /app/scripts/start_vllm.sh && chmod +x /app/scripts/start_vllm.sh

# Default serving & PagedAttention settings baked into image (override with -e if needed)
ENV MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep \
    SERVED_MODEL_NAME=casper-0.6b \
    VLLM_HOST=0.0.0.0 \
    VLLM_PORT=8000 \
    KV_BLOCK_SIZE=16 \
    KV_CACHE_DTYPE=auto \
    GPU_MEMORY_UTILIZATION=0.75 \
    ENABLE_PREFIX_CACHING=true \
    ENABLE_CHUNKED_PREFILL=true \
    MAX_NUM_SEQS=16 \
    MAX_NUM_BATCHED_TOKENS=2048 \
    MAX_MODEL_LEN=4096

EXPOSE 8000

ENTRYPOINT ["/bin/bash", "/app/scripts/start_vllm.sh"]
