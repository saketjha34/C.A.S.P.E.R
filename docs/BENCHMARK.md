# Casper — Benchmarking & Evaluation Report

This document details the **evaluation methodology** and **measured results** across both **Fine-Tuning Validation** and **Live vLLM Serving** for **Casper (`casper-0.6b-6ep`)** on a single **GPU**.

---

## 1. Benchmarking & Evaluation Methodology

Casper is evaluated across three complementary dimensions:

1. **Fine-Tuning Validation (`293` held-out samples):**
   - Measures **Policy Compliance (%)** against numeric and lifecycle rules, **Refusal Failure Rate (%)** on out-of-policy requests, **Escalation Classification** (Precision, Recall, F1, confusion matrix), **ROUGE-L (%)**, **Semantic Similarity (%)** (sentence embeddings), and **Avg / p95 latency**.
2. **Structured Escalation Routing (`25` multi-tenant SaaS & support cases):**
   - Evaluates deterministic **Guided JSON Schema** routing (`"escalate"` vs. `"not_escalate"`) across plan upgrades/downgrades, monthly/annual cancellations, seat/storage limits, billing/GST invoices, failed payments, SSO, 2FA lockouts, fraud, legal/DPA, and data recovery.
3. **vLLM PagedAttention Stress & Concurrency Sweep (`160` requests total):**
   - Sweeps concurrency levels `c = 1, 4, 8, 16` (`40` requests per level) with shared system-policy prefixes to measure **Time-to-First-Token (TTFT)**, **Avg / p50 / p95 / p99 end-to-end latency**, **Aggregate Throughput (`tok/s`)**, and live **Prometheus `/metrics` KV-cache utilization** (`vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`).

---

## 2. Fine-Tuning Validation Results (`293` Samples, 6-Epoch Run)

| Metric | Measured Value |
| :--- | ---: |
| **Samples Evaluated** | `293` |
| **Policy Compliance** | **94.20%** |
| **Escalation Precision** | **92.31%** |
| **Escalation Recall** | **96.00%** |
| **Escalation F1** | **94.12%** |
| **Semantic Similarity** | **90.16%** |
| **ROUGE-L** | **60.33%** |
| **Refusal Failure Rate** | `26.67%` |
| **Avg Latency** | `846.6 ms` |
| **p95 Latency** | `1,890.8 ms` |
| **Avg Output Tokens** | `70.2` |

### Validation Confusion Matrix (`not_escalate` vs. `escalate`)
| Actual \ Predicted | `not_escalate` | `escalate` |
| :--- | ---: | ---: |
| **`not_escalate`** | `266` (TN) | `2` (FP) |
| **`escalate`** | `1` (FN) | `24` (TP) |

---

## 3. Structured Escalation Routing Results (`25` SaaS Support Cases)

Evaluated against the live `casper-0.6b-6ep` vLLM container with Guided JSON Schema enforcement:

| Metric | Measured Value |
| :--- | ---: |
| **Total Cases Evaluated** | `25` |
| **Correct Decisions** | **25 / 25** |
| **Routing Accuracy** | **100.00%** |
| **Escalate Precision / Recall / F1** | **100.00% / 100.00% / 100.00%** |
| **Confusion Matrix** | `TN = 21, FP = 0 \| FN = 0, TP = 4` |
| **Avg Latency** | `749.3 ms` |
| **Avg Throughput** | `99.9 tok/s` |

---

## 4. Serving Throughput & PagedAttention Concurrency Sweep

Tested on a **single GPU** with `KV_BLOCK_SIZE=16`, `GPU_MEMORY_UTILIZATION=0.75`, `ENABLE_PREFIX_CACHING=true`, `ENABLE_CHUNKED_PREFILL=true`, and `MAX_NUM_SEQS=16`:

| Concurrency | Requests | Wall Time | Avg TTFT | Avg Latency | p50 / p95 / p99 Latency | Aggregate Throughput | Peak KV Cache Used |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `40 / 40` | `22.79 s` | `30.5 ms` | `569.7 ms` | `369.7 / 1,480.1 / 1,639.4 ms` | **109.5 tok/s** | `2.06%` |
| **4** | `40 / 40` | `9.07 s` | `32.3 ms` | `784.7 ms` | `420.7 / 2,252.2 / 4,104.2 ms` | **344.6 tok/s** | `4.57%` |
| **8** | `40 / 40` | `5.49 s` | `27.0 ms` | `766.1 ms` | `458.4 / 1,761.3 / 2,568.1 ms` | **527.7 tok/s** | `5.47%` |
| **16** | `40 / 40` | `2.68 s` | **25.3 ms** | `750.6 ms` | `516.8 / 1,742.2 / 2,343.2 ms` | **924.2 tok/s** | `8.43%` |

```mermaid
xychart-beta
    title "Casper vLLM Aggregate Throughput Scaling (Single GPU)"
    x-axis ["c=1", "c=4", "c=8", "c=16"]
    y-axis "Throughput (tok/s)" 0 --> 1000
    bar [109.5, 344.6, 527.7, 924.2]
    line [109.5, 344.6, 527.7, 924.2]
```

### Key Takeaways
- **Near-linear throughput scaling:** Throughput grows **8.4×** from `109.5 tok/s` (`c=1`) to **`924.2 tok/s`** (`c=16`) with **0 failed requests** and **0 queued/waiting requests** (`vllm:num_requests_waiting = 0.0`).
- **Low, flat TTFT:** Automatic Prefix Caching keeps Time-to-First-Token around **`25–32 ms`** even under 16× concurrency.
- **Ample KV-cache headroom:** Peak KV cache usage reached only **`8.43%`** at `c=16`, leaving significant headroom for larger batches on cloud GPUs.
