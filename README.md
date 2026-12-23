# Casper: Fine-Tuned SaaS Support LLM & vLLM Serving Platform

**Casper** is an end-to-end, production-oriented **Small Language Model (SLM) fine-tuning, serving, and deterministic routing platform** built around `Qwen/Qwen3-0.6B` (`casper-0.6b`). It demonstrates how a SaaS engineering team can replace expensive, high-latency proprietary API calls for routine Tier-1 customer support with a **private, self-hosted 0.6B model** that runs on a single **6 GB GPU** (such as an RTX 4050 locally or an NVIDIA L4 in the cloud).

The repository covers the complete LLM engineering lifecycle:
1. **Domain-Specific Fine-Tuning (`finetuning/`):** Uses **Unsloth 4-bit QLoRA** (`<= 4.2 GB` training VRAM) on `2,707` training / `293` validation examples (combining Hugging Face Bitext support data with CloudPulse SaaS policy, refusal, clarification, and escalation scenarios) so the model strictly obeys numeric business rules rather than guessing.
2. **High-Throughput Inference Serving (`serving/`):** Packages **vLLM 0.8.5** in a slim CUDA 12.4 Docker container configured with **PagedAttention** (`16`-token KV blocks), **Automatic Prefix Caching** (reusing shared company policy prompts across concurrent tickets), and **Chunked Prefill**.
3. **100% Deterministic Escalation Routing (`SupportDecision`):** Uses vLLM **Guided JSON Schema decoding** (`response_format={"type": "json_schema", "strict": True}`) to mathematically constrain output tokens into `{"decision": "escalate" | "not_escalate", "reply": "..."}`, eliminating fragile regex/keyword escalation heuristics.
4. **Evaluation & Stress Benchmarking:** Includes automated validation scoring (`eval_val_set.py`), a 25-case SaaS routing test suite (`test_support_cases.py`), and a PagedAttention concurrency/TTFT benchmark (`benchmark_kv_cache.py`).

---

## Problem Statement

**CloudPulse**, a growing B2B/Consumer SaaS platform serving **20,000+ active workspaces**, handles **15,000+ monthly support tickets**, of which **55–65%** are repetitive, policy-bound **Subscription, Billing, Seat/Usage Limit, and Account Access** inquiries (e.g., upgrade proration, 5-seat Starter downgrade caps, 14-day annual refund windows, 7-day failed-payment grace periods, non-retroactive GST/VAT invoices, and SAML SSO vs. 2FA lockouts).

- **Rule-based bots** fail on natural phrasing and multi-constraint questions.
- **Large proprietary LLM APIs** (GPT / Claude) are costly at scale, send sensitive billing context off-premises, and can hallucinate unauthorized refunds or policy exceptions.
- **Unfine-tuned small open models** (`Qwen3-0.6B` base) suffer from generic helpfulness bias—agreeing to out-of-policy requests instead of enforcing cutoffs or escalating safely.

**Casper's Goal:** Serve a **Layer 1 fine-tuned local model** that resolves routine policy-driven queries in under a second with strict policy compliance, while **deterministically escalating** high-risk or complex cases (sole-admin 2FA lockouts, suspected fraud, legal/DPA redlines, deleted workspace recovery) to a **Layer 2 frontier agent or human specialist**.

> Read the full specification in **[PROBLEM-STATEMENT.md](PROBLEM-STATEMENT.md)**.

---

## 1. What the Served LLM Solves

| Challenge in SaaS Support | How Casper Solves It | Verified Metric |
| :--- | :--- | :--- |
| **Hallucinated / out-of-policy answers** | 4-bit QLoRA fine-tuning on 3,000 policy-grounded & adversarial examples (`2,707` train / `293` val) | **94.2%** policy compliance (`val.jsonl`) |
| **Fragile keyword-based escalation** | vLLM token-level **Guided JSON Schema** (`SupportDecision`: `"escalate"` \| `"not_escalate"`) | **25/25 (100.0%)** routing accuracy, `0` FP/FN |
| **High proprietary API cost & latency** | Self-hosted `0.6B` model on a single 6 GB GPU (or Cloud L4) with zero per-token API fees | **749.3 ms** avg structured latency (`99.9 tok/s`) |
| **Slow concurrent ticket bursts** | **vLLM 0.8.5 PagedAttention** (`block_size=16`) + **Automatic Prefix Caching** for shared system policies | **924.2 tok/s** at concurrency 16 (`25.3 ms` TTFT) |

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph SaaS ["SaaS Microservices (Company Infrastructure)"]
        BFF["Support Chat BFF / Widget"]
        Billing["Billing & Subscription Service"]
        Triage["Ticket Triage Worker"]
    end

    subgraph Auth ["Recommended Production Layer"]
        GW["API Gateway / Auth Proxy (API Keys + Rate Limits + Tenant Policy Injection)"]
    end

    subgraph CasperServing ["Casper Serving Container (:8000/v1)"]
        VLLM["vLLM 0.8.5 OpenAI API + Guided JSON Decoder"]
        PA["PagedAttention KV Cache (16-tok blocks + Prefix Cache)"]
        Model["Merged Fine-Tuned Model (/models/finetuned/casper-qwen3-0.6b-6ep)"]
        VLLM --> PA --> Model
    end

    L2["Layer 2: Human Specialist Queue / Frontier Agent (GPT / Claude)"]

    BFF --> GW
    Billing --> GW
    Triage --> GW
    GW -- "POST /v1/chat/completions (SupportDecision JSON Schema)" --> VLLM
    GW -- "decision == 'escalate'" --> L2
```

---

## 3. Repository Structure

```text
CASPER/
├── README.md                       # Project overview, deployment & SaaS integration guide
├── PROBLEM-STATEMENT.md            # CloudPulse SaaS Tier-1 support problem statement
├── models/
│   ├── base/                       # Base Qwen/Qwen3-0.6B weights (used for fine-tuning)
│   └── finetuned/
│       └── casper-qwen3-0.6b-6ep/  # Final 6-epoch merged 16-bit model (served by vLLM)
├── serving/                        # Self-contained vLLM server, client, benchmark & library
│   ├── .env.example                # Serving, KV-cache, and Hugging Face env template
│   ├── Dockerfile                  # CUDA 12.4.1 + Python 3.11 + vLLM 0.8.5 image
│   ├── requirements.txt            # Client/benchmark Python dependencies
│   ├── README.md                   # Complete serving, client, benchmark & deployment guide
│   ├── lib/                        # ServingSettings, LLMClient, ThinkingParser, SupportRouter, SupportDecision
│   ├── scripts/                    # download_model.py & start_vllm.sh
│   ├── client/                     # test_support_cases.py (25 cases + accuracy report) & cli_chat.py
│   ├── benchmark/                  # benchmark_kv_cache.py (TTFT, prefix cache, concurrency sweep)
│   └── docs/                       # PagedAttention & KV cache architecture notes
└── finetuning/                     # Unsloth 4-bit QLoRA training & validation evaluation
    ├── README.md                   # Complete uv setup, CLI flags & Train->Export->Eval guide
    ├── configs/train_config.yaml   # Model, LoRA, dataset & optimizer hyperparameters
    ├── data/                       # Raw/processed train.jsonl & val.jsonl
    ├── lib/                        # Dataset formatter, callbacks, metrics & plots
    ├── scripts/                    # prepare_dataset.py, train_unsloth.py, export_model.py, eval_val_set.py
    └── outputs/runs/train_6ep/     # 6-epoch checkpoints, LoRA adapter, loss curve & eval/
```

---

## 4. Quickstart (End-to-End)

### Prerequisites
- **OS:** Windows 11 (WSL2 + Docker Desktop with NVIDIA GPU support) or Linux.
- **GPU:** NVIDIA GPU with **>= 6 GB VRAM** (tested on RTX 4050 6 GB locally; compatible with NVIDIA L4 / T4 / A10G in cloud).
- **Python & `uv`:** Python **3.11** managed via `uv` (`pyproject.toml` + `.python-version` in both `serving/` and `finetuning/`).

> New clone? Follow **[SETUP.md](SETUP.md)** for full first-time setup (`uv sync`, model download, Docker build, and verification).

### Step 1 — Serve the Fine-Tuned Model (Docker)
```powershell
cd serving
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

docker build -t casper .
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep `
  -e SERVED_MODEL_NAME=casper-0.6b-6ep `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
```
Wait for `Application startup complete`, press `Ctrl+C`, and verify with `curl.exe http://localhost:8000/v1/models`.

### Step 2 — Run the 25-Case Routing Accuracy Suite & Benchmarks
```powershell
# In serving\ with .venv active:
$env:SERVED_MODEL_NAME="casper-0.6b-6ep"
python client\test_support_cases.py

# Run concurrency sweep benchmark (1, 4, 8, 16 workers):
python benchmark\benchmark_kv_cache.py --sweep
```

> Full instructions: **[serving/README.md](serving/README.md)** | **[finetuning/README.md](finetuning/README.md)**

---

## 5. Deployment Requirements (Local & Cloud)

| Requirement | Local Workstation | Cloud Production (e.g. Cloud Run / ECS / GKE) |
| :--- | :--- | :--- |
| **Container Image** | `casper` (`nvidia/cuda:12.4.1-runtime-ubuntu22.04`, Python 3.11, `vllm==0.8.5`) | Same `casper` image pushed to Artifact Registry / ECR |
| **GPU & VRAM** | NVIDIA RTX 4050 (6 GB VRAM), `GPU_MEMORY_UTILIZATION=0.75` | NVIDIA L4 (24 GB) or T4 (16 GB); can raise `MAX_NUM_SEQS=64` |
| **Model Weights** | Host `models/finetuned/...` mounted to `/models` (`~1.2 GB` in BF16) | Bake into image or mount from GCS/S3/PVC at `/models` |
| **Network Security** | Bound to `localhost:8000` for dev testing | **Private VPC only** (`--api-key $VLLM_INTERNAL_KEY` behind an API Gateway) |

---

## 6. SaaS Integration Boilerplate

In a SaaS platform, **never let browsers or untrusted clients call vLLM directly**. Instead, your backend services (Support Chat BFF, Billing Webhook Worker, Ticket Triage Service) inject the tenant's **authoritative policy prompt** from your database/config and request a **Guided JSON `SupportDecision`**.

### Option A — Shared Python Service Client (`openai` SDK)
Use this inside any FastAPI / Django / Celery microservice (`pip install openai pydantic`):

```python
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"]
    reply: str


class CasperSupportClient:
    """Reusable SaaS microservice client for Casper vLLM."""

    def __init__(self, base_url: str, api_key: str, model: str = "casper-0.6b-6ep") -> None:
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=30.0)

    def resolve_ticket(self, tenant_policy: str, user_message: str) -> SupportDecision:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional customer support assistant. "
                        "Follow the supplied business policy strictly. Never invent rules. "
                        "Set decision to 'escalate' ONLY when human intervention, fraud/security, "
                        "legal/DPA review, or sole-admin 2FA lockout is required.\n\n"
                        f"Policy:\n{tenant_policy}"
                    ),
                },
                {"role": "user", "content": user_message},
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
            # Guided JSON constrains the first token to '{', so disable <think> tags.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return SupportDecision.model_validate_json(response.choices[0].message.content)
```

### Option B — LangChain Integration (`langchain-openai` + Structured Output)
For AI orchestration services built on LangChain / LangGraph (`pip install langchain-openai pydantic`):

```python
from typing import Literal
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class SupportDecision(BaseModel):
    decision: Literal["escalate", "not_escalate"] = Field(
        description="Use 'escalate' only for human/security/legal/sole-admin 2FA lockout; else 'not_escalate'."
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
    ("system", "Follow CloudPulse policy strictly."),
    ("human", "I am the sole admin and lost my 2FA device."),
])
# result.decision -> "escalate"
```

### Option C — How Different SaaS Services Consume Casper
1. **In-App Support Chat BFF (FastAPI / Node):** Authenticates the logged-in user, loads the workspace's plan & CloudPulse policy, calls `CasperSupportClient.resolve_ticket(...)`. If `decision == "not_escalate"`, streams/returns `reply` immediately; if `decision == "escalate"`, creates a Zendesk/Intercom/Layer-2 ticket with the conversation transcript.
2. **Billing & Dunning Service (Stripe Webhook Worker):** On `invoice.payment_failed` or cancellation inquiries, passes the account's billing state in the system prompt so Casper explains exact grace-period dates or annual refund eligibility without hallucinating exceptions.
3. **Async Ticket Triage Worker (Celery / BullMQ):** Pre-screens inbound email/form tickets in batches (`concurrency=8..16`, up to `924 tok/s`), auto-drafting policy-compliant replies for `not_escalate` tickets and priority-routing `escalate` tickets to security/legal queues.
4. **API Key & Access Control (Gateway Pattern):** For multi-service or external partner access, place an auth proxy in front of vLLM (`Authorization: Bearer csp_live_...`, hashed with SHA-256 in DB, per-tenant scopes & revocation) and lock down vLLM port `8000` with `--api-key $VLLM_INTERNAL_KEY`.
