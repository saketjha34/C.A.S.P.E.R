# Casper Serving Guide (vLLM + PagedAttention + Guided JSON Routing)

Self-contained **CUDA 12.4 + Python 3.11 + vLLM 0.8.5** inference, deterministic routing, client, and benchmarking runtime for **Casper** (`Qwen/Qwen3-0.6B` base or fine-tuned merged checkpoints).

---

## 1. What the Served LLM Solves

1. **Zero-Hallucination Policy Enforcement:** Serves the fine-tuned `casper-0.6b` checkpoint (`~1.2 GB` BF16) to answer SaaS billing, plan upgrade/downgrade, refund, invoice, and access questions strictly within company policy.
2. **100% Guaranteed Escalation Routing (`SupportDecision`):** Uses vLLM **Guided JSON Schema decoding** (`response_format={"type": "json_schema", "strict": True}`) to constrain output tokens so every response emits an exact `decision` (`"escalate"` or `"not_escalate"`) plus `reply`—eliminating fragile regex/keyword checks (**25/25 = 100.0% routing accuracy** on `client/prompts/support_cases.json`).
3. **High-Concurrency Throughput on 6 GB VRAM:** Uses **PagedAttention** (`KV_BLOCK_SIZE=16`), **Automatic Prefix Caching** (reusing shared system/policy KV blocks across requests), and **Chunked Prefill**—reaching **924.2 tok/s at concurrency 16** with **25.3 ms avg TTFT** on an RTX 4050.

---

## 2. Architecture & Implementation Overview

```mermaid
flowchart LR
    subgraph ClientLayer ["Client & Benchmark (Python + OpenAI SDK)"]
        CLI["client/cli_chat.py"]
        Cases["client/test_support_cases.py"]
        Bench["benchmark/benchmark_kv_cache.py"]
        Lib["lib/ (Settings, LLMClient, ThinkingParser, SupportRouter, SupportDecision)"]
        CLI --> Lib
        Cases --> Lib
        Bench --> Lib
    end

    subgraph DockerGPU ["Docker Container: casper (CUDA 12.4 + vLLM 0.8.5)"]
        Entry["scripts/start_vllm.sh"]
        VLLM["vLLM OpenAI API (:8000/v1) + Guided JSON"]
        PA["PagedAttention Block Allocator + Prefix Cache"]
        Entry --> VLLM --> PA
    end

    Models[("../models/ (Mounted to /models)")]

    Lib -- "HTTP /v1/chat/completions & /metrics" --> VLLM
    Models -- "Base or Fine-Tuned Weights" --> VLLM
```

### How Each Component Works
- **Container & Entrypoint (`Dockerfile`, `scripts/start_vllm.sh`):**  
  Built on `nvidia/cuda:12.4.1-runtime-ubuntu22.04` with Python 3.11, `vllm==0.8.5`, and `gcc` (for Triton runtime compilation). `start_vllm.sh` symlinks `libcuda.so.1` → `libcuda.so` on WSL2, reads `MODEL_PATH`, `SERVED_MODEL_NAME`, and PagedAttention flags, and launches `vllm serve`.
- **PagedAttention & Custom KV Cache:**  
  Instead of pre-allocating contiguous `max_model_len` KV buffers per request, vLLM splits KV memory into **16-token blocks** (`KV_BLOCK_SIZE=16`), shares identical system/policy prefixes across requests (`ENABLE_PREFIX_CACHING=true`), chunks long prefills (`ENABLE_CHUNKED_PREFILL=true`), and reserves `GPU_MEMORY_UTILIZATION=0.75` of VRAM.
- **Modular `lib/` Package:**  
  - `lib/config/settings.py`: `ServingSettings` (`pydantic-settings`) loading `serving/.env` (including `HF_TOKEN` and `HF_ENDPOINT`).
  - `lib/models.py`: `SupportDecision` (`decision: Literal["escalate", "not_escalate"]`, `reply: str`), `GenerationResult`, and `RoutedSupportResult`.
  - `lib/thinking.py`: `ThinkingParser` separating `<think>...</think>` reasoning from the final user-facing output in standard chat mode.
  - `lib/llm_client.py`: `LLMClient` providing `chat()`, `chat_structured()` (Guided JSON Schema), `stream_chat()`, `is_healthy()`, and `fetch_kv_cache_metrics()`.
  - `lib/router.py`: `SupportRouter` calling `chat_structured(..., SupportDecision)` for deterministic Layer 1 vs. Layer 2 (`FallbackAgent`) routing.

### Guided JSON Routing Flow

```mermaid
sequenceDiagram
    participant Service as SaaS Backend / Test Runner
    participant Router as SupportRouter + LLMClient
    participant Server as vLLM (:8000/v1)
    participant KV as PagedAttention KV Pool

    Service->>Router: system policy + customer message
    Router->>Server: POST /v1/chat/completions (json_schema=SupportDecision, enable_thinking=False)
    Server->>KV: Reuse cached policy prefix blocks + allocate 16-tok decode blocks
    Server-->>Router: Token-masked JSON {"decision": "escalate"|"not_escalate", "reply": "..."}
    Router->>Router: Validate with SupportDecision.model_validate_json()
    Router-->>Service: Guaranteed decision + clean reply + latency/tok/s
```

---

## 3. First-Time Setup & Model Download (from `serving\`)

1. **Create and configure `serving\.env`:**
   ```powershell
   cd serving
   Copy-Item .env.example .env
   ```
   Open `serving\.env` and configure:
   - `MODEL_PATH` & `SERVED_MODEL_NAME`: default model path and alias inside Docker.
   - `KV_BLOCK_SIZE`, `GPU_MEMORY_UTILIZATION`, `MAX_MODEL_LEN`: PagedAttention KV-cache limits.
   - `HF_TOKEN` *(optional)*: your Hugging Face read token (`https://huggingface.co/settings/tokens`) for faster/authenticated Hub downloads.
   - `HF_ENDPOINT` *(optional)*: set `HF_ENDPOINT=https://hf-mirror.com` if your network resets connections to `huggingface.co`.

2. **Create the Python virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Optional — Download the Base model (`Qwen/Qwen3-0.6B`) into `..\models\base\Qwen3-0.6B\`:**
   *(Only needed if you haven't downloaded the base model yet; automatically reads `HF_TOKEN` and `HF_ENDPOINT` from `serving\.env`.)*
   ```powershell
   python scripts\download_model.py
   ```

4. **Build the Casper vLLM Docker image:**
   ```powershell
   docker build -t casper .
   ```

---

## 4. Running Base vs. Fine-Tuned Models Explicitly

`..\models` on the host is mounted to `/models` inside the container. Switch between **Base** and **Fine-Tuned** models explicitly via `-e MODEL_PATH` and `-e SERVED_MODEL_NAME`:

### Option A — Run the **Fine-Tuned** Model (Recommended)
```powershell
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep `
  -e SERVED_MODEL_NAME=casper-0.6b-6ep `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
```

### Option B — Run the **Base** Model (`Qwen/Qwen3-0.6B`)
```powershell
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/base/Qwen3-0.6B `
  -e SERVED_MODEL_NAME=qwen3-0.6b-base `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
```

Wait until `Application startup complete` appears, then press `Ctrl+C` to detach logs. Verify the active model alias:
```powershell
curl.exe -s http://localhost:8000/v1/models
```

### Stop & Free GPU Memory
```powershell
docker rm -f casper
```

---

## 5. Client Tests & Benchmarks (from `serving\`)

Ensure `.\.venv\Scripts\Activate.ps1` is active and `$env:SERVED_MODEL_NAME` matches your running container (`casper-0.6b-6ep` or `qwen3-0.6b-base`):

### Client Runners (`client\`)
```powershell
$env:SERVED_MODEL_NAME="casper-0.6b-6ep"

# Run all 25 support cases with Guided JSON SupportDecision & print full accuracy report
python client\test_support_cases.py

# Run first 5 cases only
python client\test_support_cases.py --limit 5

# Interactive terminal chat (/think, /hide, /exit)
python client\cli_chat.py
```
Reports are saved to `client\results\latest_test_report.md` and `latest_test_report.json` (observed: **25/25 = 100.0% routing accuracy**, `749.3 ms` avg latency, `99.9 tok/s`).

### PagedAttention & Throughput Benchmarks (`benchmark\`)
```powershell
# Preset stress profiles: light | medium | stress | heavy
python benchmark\benchmark_kv_cache.py --profile medium

# Compare Warm Prefix Cache vs. Cold Uncached Prefix (measures APC TTFT speedup)
python benchmark\benchmark_kv_cache.py --profile medium --compare-prefix

# Concurrency scaling sweep (1, 4, 8, 16 workers)
python benchmark\benchmark_kv_cache.py --sweep
```
Results are saved to `benchmark\results\latest_benchmark.json` and `latest_benchmark.md` (observed sweep on RTX 4050: `109.5 tok/s` @ c=1 → `344.6 tok/s` @ c=4 → `527.7 tok/s` @ c=8 → **`924.2 tok/s` @ c=16**).

---

## 6. SaaS Integration Boilerplate & Deployment

### A. Quick `curl.exe` Test (PowerShell)
```powershell
curl.exe -X POST http://localhost:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{
    "model": "casper-0.6b-6ep",
    "messages": [
      {"role": "system", "content": "Follow policy strictly. Set decision to escalate only if human/security/legal/sole-admin 2FA lockout intervention is required."},
      {"role": "user", "content": "I am the sole admin and lost my 2FA device."}
    ],
    "temperature": 0.2,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "SupportDecision",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "decision": {"type": "string", "enum": ["escalate", "not_escalate"]},
            "reply": {"type": "string"}
          },
          "required": ["decision", "reply"],
          "additionalProperties": false
        }
      }
    }
  }'
```

### B. OpenAI Python SDK (`openai` + `pydantic`)
```python
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"]
    reply: str


client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="casper-0.6b-6ep",
    messages=[
        {"role": "system", "content": "Follow policy strictly. Escalate only when required."},
        {"role": "user", "content": "I am the sole admin and lost my 2FA device."},
    ],
    temperature=0.2,
    max_tokens=256,
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "SupportDecision",
            "strict": True,
            "schema": SupportDecision.model_json_schema(),
        },
    },
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

result = SupportDecision.model_validate_json(response.choices[0].message.content)
print(result.decision, result.reply)
```

### C. LangChain SDK (`langchain-openai` + `.with_structured_output`)
```python
from typing import Literal
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"] = Field(
        description="Use 'escalate' only for human/security/legal/sole-admin 2FA lockout; else 'not_escalate'."
    )
    reply: str = Field(description="Policy-grounded customer reply.")


llm = ChatOpenAI(
    model="casper-0.6b-6ep",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.2,
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
).with_structured_output(SupportDecision, method="json_schema", strict=True)

result: SupportDecision = llm.invoke([
    ("system", "Follow CloudPulse policy strictly."),
    ("human", "I am the sole admin and lost my 2FA device."),
])
```

### D. Production Deployment & Multi-Service Integration
- **Cloud GPU Deployment:** Push the `casper` Docker image to your container registry and run on a GPU instance (e.g., Cloud Run L4, AWS ECS g5/g4dn, or GKE). For 16–24 GB GPUs, increase `MAX_NUM_SEQS=64` and `GPU_MEMORY_UTILIZATION=0.85`.
- **API Key & Access Control:** Do not expose vLLM port `8000` publicly. Place an API Gateway (e.g., FastAPI proxy) in front of vLLM that validates per-tenant `Authorization: Bearer csp_live_...` keys (hashed with SHA-256 in Postgres/Redis, supporting creation, rotation, and `DELETE /v1/keys/{id}` revocation), injects the tenant's authoritative policy prompt, and calls vLLM internally with `--api-key $VLLM_INTERNAL_KEY`.
- **SaaS Service Touchpoints:**
  - *Chat BFF:* Returns `reply` immediately when `decision == "not_escalate"`, or opens a human/Layer-2 ticket when `decision == "escalate"`.
  - *Billing / Dunning Workers:* Answers proration, grace-period, and invoice questions using live subscription metadata injected into the system prompt.
  - *Ticket Triage Queue:* Pre-classifies and drafts responses for inbound email/support forms in parallel batches.

---

## 7. Development Workflow

```mermaid
flowchart TD
    Edit["Edit inside serving/"] --> Which{"What changed?"}
    Which -- "client/, benchmark/, lib/llm_client.py, lib/router.py" --> Direct["No Docker rebuild/restart -> re-run python script"]
    Which -- ".env or new model in ../models/" --> Restart["Restart container: docker rm -f casper && docker run ..."]
    Which -- "Dockerfile, scripts/, lib/config/" --> Rebuild["Rebuild (~1-2s cached) + restart: docker build -t casper . && docker run ..."]
```
