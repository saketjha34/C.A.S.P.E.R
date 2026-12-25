# Casper — Fine-Tuned Support LLM & vLLM Serving Platform

## What This Project Is All About

**Casper** is an end-to-end **Small Language Model (SLM) fine-tuning and high-throughput serving platform** built on **`Qwen/Qwen3-0.6B`** (`casper-0.6b`). It is designed to run privately on a single **local GPU or cloud GPU**, delivering fast, policy-grounded responses with **structured escalation** for customer-facing applications.

### Model & Core Capabilities
- **Base & Fine-Tuned Model:** Built on `Qwen/Qwen3-0.6B` and adapted via **Unsloth 4-bit QLoRA** on 3,000 curated policy, refusal, clarification, and escalation examples, then merged into 16-bit weights for production inference.
- **Policy-Grounded Reasoning:** Strictly follows supplied business rules, numeric cutoffs, and eligibility constraints, refusing out-of-policy requests or asking concise clarifying questions instead of hallucinating exceptions.
- **Structured Escalation:** Enforces deterministic structured output at the serving layer so every response reliably separates routine resolutions from high-risk or complex cases that require human or frontier-model escalation.
- **High-Throughput vLLM Serving:** Packaged in a **CUDA 12.4 + vLLM 0.8.5** container with **PagedAttention**, **Automatic Prefix Caching**, and **Chunked Prefill** for low Time-to-First-Token (TTFT) and high concurrent throughput.
- **Evaluation & Stress Benchmarking:** Includes validation accuracy scoring, structured routing verification, and concurrency/KV-cache throughput sweeps.

---

## Documentation

| Guide | Description |
| :--- | :--- |
| **[docs/PROBLEM-STATEMENT.md](docs/PROBLEM-STATEMENT.md)** | Business context, limitations of existing approaches, and technical objectives |
| **[docs/SETUP.md](docs/SETUP.md)** | Complete first-time repository setup using `uv`, Python 3.11, and Docker |
| **[docs/BENCHMARK.md](docs/BENCHMARK.md)** | Benchmarking methodology, fine-tuning validation metrics, and vLLM concurrency results |
| **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** | Cloud deployment (GCP, AWS, Azure), model storage, API URL routing, and live serving architecture |
| **[serving/README.md](serving/README.md)** | Serving configuration, client runners, and KV-cache benchmark commands |
| **[finetuning/README.md](finetuning/README.md)** | Dataset preparation, QLoRA training CLI, LoRA merging, and validation evaluation |

---

## 1. Key Capabilities & Verified Metrics

| Capability | Technique | Measured Result |
| :--- | :--- | :--- |
| **Policy Compliance** | 4-bit QLoRA fine-tuning (`2,707` train / `293` val) | **94.20%** compliance on held-out validation |
| **Structured Escalation** | Token-constrained structured output on serving layer | **25 / 25 (100.0%)** routing accuracy (`0` FP/FN) |
| **Low-Latency Inference** | `0.6B` BF16 weights on a single GPU | **749.3 ms** avg structured latency |
| **Concurrent Throughput** | vLLM PagedAttention + Automatic Prefix Caching | **924.2 tok/s** at concurrency 16 (`25.3 ms` TTFT) |

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph SaaS ["SaaS Services"]
        BFF["Chat BFF / Widget"]
        Billing["Billing Service"]
        Triage["Ticket Triage Worker"]
    end

    subgraph Gateway ["API Gateway / Auth Proxy"]
        GW["API Key Validation + Rate Limits + Policy Injection"]
    end

    subgraph Serving ["Casper vLLM Container (:8000/v1)"]
        VLLM["vLLM 0.8.5 OpenAI-Compatible API"]
        PA["PagedAttention KV Cache + Prefix Cache"]
        Model["casper-0.6b-6ep Weights"]
        VLLM --> PA --> Model
    end

    L2["Layer 2: Human Specialist / Frontier Agent"]

    BFF --> GW
    Billing --> GW
    Triage --> GW
    GW -- "POST /v1/chat/completions" --> VLLM
    GW -- "Escalated" --> L2
```

---

## 3. Repository Structure

```text
CASPER/
├── README.md
├── .gitignore
├── docs/
│   ├── PROBLEM-STATEMENT.md
│   ├── SETUP.md
│   ├── BENCHMARK.md
│   └── DEPLOYMENT.md
├── models/
│   ├── base/                       # Downloaded Qwen/Qwen3-0.6B base weights
│   └── finetuned/                  # Exported merged 16-bit fine-tuned checkpoints
├── serving/                        # vLLM Docker runtime, Python client & benchmark suite
└── finetuning/                     # Unsloth 4-bit QLoRA training & validation evaluation
```

---

## 4. Quickstart (End-to-End)

> **First-time setup?** Follow **[docs/SETUP.md](docs/SETUP.md)** for full `uv` environment setup, CUDA 12.4 configuration, and fine-tuning steps.

### Step 1 — Configure Environment & Download `Qwen/Qwen3-0.6B`
```powershell
cd serving
Copy-Item .env.example .env
uv sync

# Download base Qwen/Qwen3-0.6B weights into ../models/base/Qwen3-0.6B/
uv run python scripts\download_model.py
```

### Step 2 — Build & Run the Casper vLLM Server (Docker)
```powershell
docker build -t casper .
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep `
  -e SERVED_MODEL_NAME=casper-0.6b-6ep `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
```
*(Wait for `Application startup complete`, press `Ctrl+C`, and verify with `curl.exe -s http://localhost:8000/v1/models`. To serve the base model instead, set `MODEL_PATH=/models/base/Qwen3-0.6B` and `SERVED_MODEL_NAME=qwen3-0.6b-base`.)*

### Step 3 — Run Routing Verification & Throughput Benchmarks
```powershell
$env:SERVED_MODEL_NAME="casper-0.6b-6ep"

# Structured escalation accuracy check (25 cases)
uv run python client\test_support_cases.py

# PagedAttention concurrency sweep (1, 4, 8, 16)
uv run python benchmark\benchmark_kv_cache.py --sweep
```

---

## 5. SaaS Integration Boilerplate

### OpenAI Python SDK
```python
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"]
    reply: str


client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=30.0)

response = client.chat.completions.create(
    model="casper-0.6b-6ep",
    messages=[
        {"role": "system", "content": "Follow the supplied business policy strictly."},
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
```

### LangChain (`langchain-openai`)
```python
from typing import Literal
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"] = Field(
        description="Escalate only when human, security, legal, or sole-admin 2FA intervention is required."
    )
    reply: str = Field(description="Policy-grounded customer response.")


llm = ChatOpenAI(
    model="casper-0.6b-6ep",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.2,
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
).with_structured_output(SupportDecision, method="json_schema", strict=True)

result: SupportDecision = llm.invoke([
    ("system", "Follow the supplied business policy strictly."),
    ("human", "I am the sole admin and lost my 2FA device."),
])
```
