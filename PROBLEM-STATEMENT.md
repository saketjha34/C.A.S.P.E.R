# Problem Statement — Casper (SaaS Tier-1 Customer Support Assistant)

## 1. Business Context
**CloudPulse** is a growing B2B/Consumer SaaS platform serving **20,000+ active workspaces**. Every month, its customer support team handles **15,000+ incoming tickets**, of which **55–65%** fall into routine, policy-driven **Subscription, Billing & Plan Lifecycle** and day-to-day account inquiries:

- **Plan Upgrades & Downgrades:** Immediate proration rules, feature unlocks, and seat-count constraints before downgrading (e.g., Starter max 5 active users).
- **Cancellation & Refund Rules:** Monthly end-of-cycle access vs. 14-day annual refund windows and post-window refusals.
- **Billing Cycles, Invoices & Failed Payments:** Renewal dates, VAT/GST invoice updates (retroactive vs. future invoices), and 7-day dunning/retry grace periods.
- **Seat & Usage Limits:** Per-tier seat caps, storage read-only/grace enforcement, and upgrade triggers.
- **Account & Access Help:** Password reset link expiry, Google OAuth vs. Enterprise SAML SSO, and sole-admin 2FA lockouts.

Handling these repetitive tickets manually causes **slow first-response times**, **high support cost**, and **delayed attention to high-risk incidents** (suspected fraud, legal/DPA redlines, and security lockouts).

---

## 2. Why Existing Approaches Fall Short
1. **Rule-based / keyword chatbots** break on natural phrasing and fail on multi-constraint queries (e.g., *"I have 8 team members on Pro and want to downgrade to Starter right now"*).
2. **Large proprietary LLM APIs** (GPT / Claude) are expensive at 15,000+ tickets/month, send sensitive customer billing context outside company infrastructure, and—without strict output constraints—can **hallucinate unauthorized refunds or exceptions**.
3. **Unfine-tuned small open models** (`Qwen/Qwen3-0.6B` base) are fast and private, but suffer from generic helpfulness bias—agreeing to out-of-policy requests instead of enforcing numeric cutoffs or escalating safely.

---

## 3. What Casper Solves (Technical Solution)
CloudPulse's **Tech / ML Platform Team** built **Casper**, a **two-tier customer support resolution & deterministic routing system** powered by a fine-tuned `Qwen/Qwen3-0.6B` model (`casper-0.6b`):

### A. Policy-Grounded Fine-Tuning (`finetuning/`)
- Fine-tunes `Qwen/Qwen3-0.6B` using **Unsloth 4-bit QLoRA** (`<= 4.2 GB VRAM` on an RTX 4050) on **3,000 curated examples** (`2,707` train / `293` val) combining **Bitext Customer Support** data with **CloudPulse SaaS policy, out-of-policy refusal, missing-info clarification, and escalation examples**.
- Trained with `train_on_responses_only=True` so loss is computed strictly on assistant policy responses.
- **Measured Validation Performance (293 samples, 6-epoch run):**
  - **Policy Compliance:** `94.2%`
  - **Escalation Precision / Recall / F1:** `92.31%` / `96.0%` / `94.12%`
  - **Semantic Similarity / ROUGE-L:** `90.16%` / `60.33%`

### B. 100% Guaranteed Escalation Routing (`serving/` Guided JSON Schema)
- Instead of fragile keyword/regex matching on free text, `SupportRouter` enforces a strict Pydantic schema (`SupportDecision`) via **vLLM Guided JSON Schema decoding** (`response_format={"type": "json_schema", "strict": True}`).
- vLLM masks invalid tokens at sampling time so every response is mathematically guaranteed to emit:
  - `decision`: strictly `"escalate"` or `"not_escalate"`
  - `reply`: clean, policy-grounded customer response
- **Measured Routing Accuracy (25-case SaaS & support suite):** **`25 / 25` (`100.0%` accuracy, `0` false positives, `0` false negatives)** at `749.3 ms` average latency.

### C. High-Throughput, Low-VRAM Serving (`vLLM 0.8.5` + PagedAttention)
- Served in a self-contained **CUDA 12.4 + Python 3.11 + vLLM 0.8.5** Docker container using **16-token PagedAttention KV blocks**, **Automatic Prefix Caching** (reusing shared company policy prompts across requests), and **Chunked Prefill**.
- **Measured Throughput (RTX 4050 6 GB):** Scales from `109.5 tok/s` (concurrency 1) to **`924.2 tok/s` at concurrency 16** with **`25.3 ms` average TTFT**.

### D. Two-Tier Resolution Flow
- **Layer 1 (`not_escalate`):** Casper resolves routine billing, plan, invoice, and access questions directly in under 1 second with full data privacy.
- **Layer 2 (`escalate`):** Complex or high-risk requests (sole-admin 2FA lockout, suspected fraud/unauthorized charges, legal/DPA redlines, deleted workspace recovery) are deterministically routed to a frontier agent (`FallbackAgent`) or human specialist queue.
