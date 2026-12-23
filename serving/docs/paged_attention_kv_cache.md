# PagedAttention & Custom KV Cache Architecture

## 1. The KV Cache Problem

During autoregressive decoding, the Transformer stores Key (K) and Value (V) tensors for every previous token so it does not recompute them at each step.

In naive serving engines:
1. **Contiguous Pre-allocation:** Each request reserves a contiguous VRAM buffer sized to `max_model_len` (e.g., `4096` tokens), even when the actual prompt + reply is only `180` tokens.
2. **Internal & External Fragmentation:** Over 60–80% of reserved KV memory sits unused, while free gaps between allocations cannot fit new requests.
3. **Throughput Bottleneck:** Even when GPU compute (tensor cores) is idle, concurrency stalls because VRAM runs out of contiguous KV slots.

---

## 2. How PagedAttention Solves It (KV Cache in Blocks)

vLLM applies OS virtual-memory paging to the KV cache:
- **Fixed-Size KV Blocks (`--block-size`):** The KV cache is partitioned into small, fixed-size blocks (e.g., `16` tokens per block).
- **Non-Contiguous Allocation:** A request's logical KV sequence maps through a block table to non-contiguous physical GPU blocks allocated **on demand** as tokens are generated.
- **Zero External Fragmentation & Near-Zero Internal Waste:** At most `block_size - 1` tokens are wasted on the final block of a sequence.
- **Automatic Prefix Caching (`--enable-prefix-caching`):** When multiple tenants or requests share the same system prompt and policy prefix, vLLM reuses the exact same physical KV blocks instead of recomputing or duplicating them.

---

## 3. Decoupling KV Cache from Model Weights & Compute

`serving/.env` and `serving/lib/config/settings.py` (`ServingSettings` via `pydantic-settings`) expose explicit controls independent of your GGUF weight quantization (`Q8_0` / `Q4_K_M`) and raw GPU compute:

| Flag | Env Var | Role |
| :--- | :--- | :--- |
| `--block-size` | `KV_BLOCK_SIZE` | Token granularity per physical KV block (`16`). |
| `--kv-cache-dtype` | `KV_CACHE_DTYPE` | KV tensor precision (`auto` or `fp8` on RTX 4050 Ada Lovelace), independent of GGUF weights. |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION` | Dedicated VRAM fraction (`0.75`) for weights + paged KV block pool. |
| `--swap-space` | `SWAP_SPACE_GIB` | CPU RAM (`4` GiB) spillover for preempted KV blocks under burst concurrency. |
| `--enable-prefix-caching` | `ENABLE_PREFIX_CACHING` | Shares KV blocks across requests with identical prefixes. |
| `--enable-chunked-prefill` | `ENABLE_CHUNKED_PREFILL` | Splits long prefills so decode latency stays smooth under load. |
| `--max-num-seqs` | `MAX_NUM_SEQS` | Max concurrent sequences sharing the paged KV pool (`16`). |
| `--max-num-batched-tokens` | `MAX_NUM_BATCHED_TOKENS` | Max tokens scheduled per forward iteration (`2048`). |

---

## 4. Observing Live KV Cache Metrics

vLLM exposes Prometheus metrics at `http://localhost:8000/metrics`. Run:

```bash
python benchmark/benchmark_kv_cache.py --requests 12 --concurrency 4
```

This reports:
- `vllm:gpu_cache_usage_perc` — fraction of allocated PagedAttention GPU blocks currently in use.
- `vllm:gpu_prefix_cache_hit_rate` — ratio of prompt tokens served directly from cached KV blocks.
- `vllm:num_requests_running` / `vllm:num_requests_waiting` — scheduler concurrency vs. queue depth.
