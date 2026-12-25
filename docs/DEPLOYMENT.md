# Casper — Cloud & Production Deployment Guide

This guide explains how the fine-tuned **Casper (`casper-0.6b`)** model is packaged, stored, routed, and deployed across cloud GPU platforms (**Google Cloud**, **AWS**, **Azure**, or on-premise Kubernetes/Docker).

---

## 1. High-Level Production Architecture

In production, **never expose the vLLM GPU server directly to the public internet**. Place a lightweight **API Gateway / Auth Proxy** in front of the private vLLM container to handle API keys, rate limiting, tenant policy injection, and Layer-2 escalation routing.

```mermaid
flowchart LR
    subgraph Clients ["SaaS Consumers"]
        Web["In-App Chat Widget / BFF"]
        Billing["Billing & Webhook Workers"]
        Triage["Ticket Triage Queue"]
    end

    subgraph Edge ["Public / VPC Ingress"]
        LB["HTTPS Load Balancer (api.yourdomain.com)"]
        GW["API Gateway / Auth Proxy (:8080)<br/>• Bearer API Key Validation<br/>• Rate Limiting & Audit Logs<br/>• Injects Tenant Policy Prompt"]
        LB --> GW
    end

    subgraph GPU ["Private GPU Compute (VPC Only)"]
        VLLM["Casper vLLM Container (:8000/v1)<br/>• CUDA 12.4 + vLLM 0.8.5<br/>• PagedAttention + Prefix Cache<br/>• Guided JSON Structured Output"]
        Store[("Model Storage<br/>GCS / S3 / PVC / Baked Image<br/>/models/finetuned/casper-qwen3-0.6b-6ep")]
        Store -- "Mounted at startup" --> VLLM
    end

    L2["Layer 2 Escalation<br/>(Human Queue / Frontier LLM)"]

    Web --> LB
    Billing --> LB
    Triage --> LB
    GW -- "Internal HTTP + --api-key<br/>POST /v1/chat/completions" --> VLLM
    GW -- "decision == 'escalate'" --> L2
```

---

## 2. Where & How the Model Is Stored and Accessed

The merged 16-bit fine-tuned checkpoint (`casper-qwen3-0.6b-6ep`) is approximately **1.2 GB** (`BF16`), making it fast to store, pull, and load into GPU VRAM:

| Storage Pattern | How It Works | Best For |
| :--- | :--- | :--- |
| **Object Storage Mount / Sync** *(GCS Bucket / AWS S3 / Azure Blob)* | Store weights in `gs://<bucket>/models/casper-qwen3-0.6b-6ep/` or `s3://<bucket>/models/...`. Sync at container startup or mount via CSI/FUSE to `/models`. | Fast model updates & rollbacks without rebuilding Docker images. |
| **Baked into Container Image** | `COPY models/finetuned/casper-qwen3-0.6b-6ep /models/finetuned/casper-qwen3-0.6b-6ep` in a production `Dockerfile` pushed to Artifact Registry / ECR. | **Serverless GPU** (e.g., Cloud Run GPU) where cold-start speed matters most. |
| **Persistent Volume Claim (PVC)** | Mount a shared read-only volume (EFS, Filestore, or GKE PD) to `/models` across multiple vLLM replicas. | **Kubernetes (GKE / EKS)** multi-replica autoscaling. |

At runtime, the container reads two environment variables:
- `MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep`
- `SERVED_MODEL_NAME=casper-0.6b-6ep`

---

## 3. Cloud Platform Deployment Options

Because Casper is packaged as a standard **CUDA 12.4.1 + vLLM 0.8.5** container exposing port `8000`, deployment is identical across cloud providers:

| Platform | Recommended Compute | GPU | Scaling & Networking |
| :--- | :--- | :--- | :--- |
| **Google Cloud (GCP)** | **Cloud Run with GPU** or **GKE Autopilot/Standard** | **Cloud GPU** | Store image in **Artifact Registry**, weights in **GCS** (or baked in image), expose via internal **Cloud Load Balancing** + VPC Connector. |
| **Amazon Web Services (AWS)** | **Amazon ECS (EC2 GPU)** or **Amazon EKS** | **Cloud GPU** | Store image in **Amazon ECR**, weights in **S3** / **EFS**, place behind an internal **ALB** inside a private VPC subnet. |
| **Azure / On-Premise** | **Azure Container Apps (GPU)**, **AKS**, or **Docker + Compose** | **Cloud / Local GPU** | Store image in **ACR** or private registry, mount Azure Files / local host volume to `/models`. |

### Recommended Cloud GPU Environment Overrides
```env
MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep
SERVED_MODEL_NAME=casper-0.6b-6ep
KV_BLOCK_SIZE=16
ENABLE_PREFIX_CACHING=true
ENABLE_CHUNKED_PREFILL=true
# On Cloud GPUs with higher VRAM, increase concurrency headroom:
GPU_MEMORY_UTILIZATION=0.85
MAX_NUM_SEQS=64
MAX_NUM_BATCHED_TOKENS=4096
MAX_MODEL_LEN=4096
```

---

## 4. API URL Routing & Live Request Flow

```mermaid
sequenceDiagram
    participant App as SaaS Backend Service
    participant GW as API Gateway (:8080)
    participant VLLM as Private vLLM (:8000/v1)
    participant L2 as Layer 2 Queue / Agent

    App->>GW: POST https://api.yourdomain.com/v1/support/chat<br/>Header: Authorization: Bearer csp_live_xxx
    GW->>GW: 1. Validate API key hash + rate limit<br/>2. Load tenant policy from DB
    GW->>VLLM: POST http://casper-internal:8000/v1/chat/completions<br/>Header: Authorization: Bearer $VLLM_INTERNAL_KEY<br/>(Structured JSON Schema: escalate | not_escalate)
    VLLM-->>GW: {"decision": "...", "reply": "..."}
    alt decision == "not_escalate"
        GW-->>App: 200 OK {handled_by: "casper", reply: "..."}
    else decision == "escalate"
        GW->>L2: Forward ticket + conversation transcript
        GW-->>App: 200 OK {handled_by: "escalated", ticket_id: "..."}
    end
```

### Live Endpoints Exposed by the Casper Container
- **`GET /health`** — Liveness/readiness probe for Cloud Run, Kubernetes, and Load Balancers.
- **`GET /v1/models`** — Verifies active model alias (`casper-0.6b-6ep`).
- **`POST /v1/chat/completions`** — OpenAI-compatible chat & structured JSON endpoint consumed by your API Gateway or backend services.
- **`GET /metrics`** — Prometheus endpoint exporting KV-cache utilization, running/waiting request counts, and token throughput for autoscaling alerts.
