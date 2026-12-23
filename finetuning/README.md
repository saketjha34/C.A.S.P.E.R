# Casper Fine-Tuning Guide (`uv` + Unsloth 4-bit QLoRA)

Self-contained fine-tuning pipeline for `Qwen/Qwen3-0.6B` using **`uv`**, **Unsloth 4-bit QLoRA (`<= 4.2 GB VRAM`)**, **Hugging Face Bitext + CloudPulse SaaS policy dataset (`2,707` train / `293` val)**, datetime-scoped run folders (`outputs/runs/<run_id>/`), and unified validation evaluation.

---

## 1. What Fine-Tuning Solves

Out-of-the-box `Qwen/Qwen3-0.6B` is fast and lightweight, but it has generic helpfulness bias—often agreeing to out-of-policy refund requests, guessing numeric cutoffs, or failing to escalate high-risk incidents.

Fine-tuning with **Unsloth 4-bit QLoRA** (`r=16`, `lora_alpha=16`, `adamw_8bit`, `train_on_responses_only=True`) adapts the model to:
1. **Enforce Numeric & Lifecycle Policies:** Proration on upgrades, 5-user Starter downgrade cap, 14-day annual refund cutoff, 7-day failed payment grace period, and non-retroactive GST/VAT invoice updates.
2. **Refuse Out-of-Policy Requests Politely:** Reject expired refund or ineligible downgrade requests without hallucinating exceptions.
3. **Ask Targeted Clarifications:** Request missing account/order details instead of guessing.
4. **Trigger Escalations Reliably:** Flag sole-admin 2FA lockouts, suspected fraud, legal/DPA redlines, and deleted workspace recovery.

### Measured 6-Epoch Validation Results (`outputs/runs/train_6ep/eval/eval_report.md`)
- **Samples Evaluated:** `293`
- **Policy Compliance:** `94.2%`
- **Escalation Precision / Recall / F1:** `92.31%` / `96.0%` / `94.12%`
- **Semantic Similarity / ROUGE-L:** `90.16%` / `60.33%`
- **Avg / p95 Latency:** `846.6 ms` / `1890.8 ms` (`70.2` avg output tokens)

---

## 2. Environment Setup (`uv` + Python 3.11 + CUDA 12.4)

### Activate Existing `.venv`
```powershell
cd finetuning
.\.venv\Scripts\Activate.ps1
```

### Recreate `.venv` from Scratch (if needed)
Requires [`uv`](https://docs.astral.sh/uv/) and an NVIDIA GPU with CUDA 12.4+ drivers:
```powershell
cd finetuning
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install --python .venv\Scripts\python.exe --torch-backend=cu124 "torch==2.6.0" "torchvision==0.21.0"
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

*(If Hugging Face Hub resets connections on your network, set `$env:HF_ENDPOINT="https://hf-mirror.com"` and/or `$env:HF_TOKEN="<your_token>"` before running scripts.)*

---

## 3. Folder Layout per Run (`outputs/runs/<run_id>/`)

Every training run creates its own isolated folder:
```text
outputs/runs/<YYYY-MM-DD_HH-MM-SS>/   (or custom --run-name)
├── checkpoints/            # Intermediate Trainer checkpoints (saved every 50 steps)
├── lora_adapter/           # Trained QLoRA adapter weights + tokenizer
├── loss_curve.png          # Train vs. Val Loss, Val Perplexity, LR schedule
├── training_summary.json   # Runtime, peak VRAM (GB), best eval loss
└── eval/                   # Created by eval_val_set.py
    ├── predictions.jsonl
    ├── eval_report.md
    ├── eval_report.json
    ├── val_metrics.png
    └── confusion_matrix.png
```

---

## 4. Complete CLI Reference (`scripts/`)

### A. `scripts/prepare_dataset.py`
Downloads Bitext customer support data (`1,500` samples) and mixes CloudPulse SaaS policy/adversarial examples (`1,500` samples) into `data/processed/train.jsonl` (`2,707` rows) & `val.jsonl` (`293` rows).

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--config` | `configs/train_config.yaml` | Path to custom training YAML config. |

```powershell
python scripts\prepare_dataset.py
python scripts\prepare_dataset.py --config configs\train_config.yaml
```

---

### B. `scripts/train_unsloth.py`
Runs 4-bit QLoRA training with `train_on_responses_only`, live ETA + VRAM logging, and automatic `loss_curve.png` generation.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--config` | `configs/train_config.yaml` | Path to custom training YAML config. |
| `--epochs` | `2` (from YAML) | Override number of training epochs (e.g., `6` or `10`). |
| `--run-name` | `YYYY-MM-DD_HH-MM-SS` | Custom folder name under `outputs/runs/`. |
| `--resume` | `None` | Path to an existing run folder to resume from its latest checkpoint. |
| `--init-from-run` | `None` | Start a new run initialized from a completed run's `lora_adapter/` weights. |
| `--max-steps` | `-1` (disabled) | Cap total steps (e.g., `2` for a quick GPU smoke test). |

**Examples:**
```powershell
# Default 2-epoch run (creates outputs/runs/<timestamp>/):
python scripts\train_unsloth.py

# 6-epoch run with a named run folder:
python scripts\train_unsloth.py --epochs 6 --run-name train_6ep

# Quick 2-step GPU smoke test:
python scripts\train_unsloth.py --max-steps 2 --run-name smoke_test

# Resume an interrupted run from its latest checkpoint:
python scripts\train_unsloth.py --resume outputs\runs\train_6ep

# Continue training 6 more epochs on top of a completed run's LoRA weights:
python scripts\train_unsloth.py --init-from-run outputs\runs\train_6ep --epochs 6 --run-name train_12ep
```

---

### C. `scripts/export_model.py` (Merging LoRA Adapters for vLLM)
Unsloth trains a lightweight **LoRA adapter** (`lora_adapter/`, ~40 MB) on top of 4-bit `Qwen3-0.6B`. `export_model.py` loads that adapter, **merges** it into full 16-bit weights (`save_method="merged_16bit"`), and writes a standalone vLLM-ready directory under `../models/finetuned/`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--config` | `configs/train_config.yaml` | Path to custom training YAML config. |
| `--run-dir` | Latest run in `outputs/runs/` | Specific run folder whose `lora_adapter/` should be merged. |
| `--export-dir` | `../models/finetuned/casper-qwen3-0.6b-v1` | Target folder for the merged 16-bit model. |

**Examples:**
```powershell
# Export the latest run to ../models/finetuned/casper-qwen3-0.6b-v1:
python scripts\export_model.py

# Export a specific run into its own versioned model folder:
python scripts\export_model.py --run-dir outputs\runs\train_6ep --export-dir ..\models\finetuned\casper-qwen3-0.6b-6ep
```

---

### D. `scripts/eval_val_set.py` (Unified Validation Evaluation)
Evaluates the currently served vLLM model against `val.jsonl` (`293` samples) and saves all reports & charts inside `outputs/runs/<id>/eval/`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | `casper-0.6b` | Served OpenAI model alias on vLLM. |
| `--base-url` | `http://localhost:8000/v1` | vLLM OpenAI endpoint URL. |
| `--run-dir` | Latest run in `outputs/runs/` | Run folder where `eval/` artifacts are saved. |
| `--concurrency` | `8` | Parallel evaluation requests. |
| `--limit` | `None` (all `293`) | Evaluate only the first N validation samples. |
| `--no-thinking` | `False` | Disable Qwen3 `<think>` mode during evaluation. |

**Examples:**
```powershell
# Evaluate latest run against http://localhost:8000/v1:
python scripts\eval_val_set.py

# Evaluate a specific run with custom concurrency and model alias:
python scripts\eval_val_set.py --run-dir outputs\runs\train_6ep --model casper-0.6b-6ep --concurrency 12

# Fast 50-sample check without thinking tokens:
python scripts\eval_val_set.py --limit 50 --no-thinking
```

---

## 5. End-to-End Workflow: Train -> Export -> Serve -> Evaluate

`eval_val_set.py` calls the running `casper` vLLM container over HTTP (`http://localhost:8000/v1`), so **you must export and start `serving/` before running `eval_val_set.py`**, and `--model` must match `SERVED_MODEL_NAME` on the container:

```powershell
# 1. Prepare dataset & train (inside finetuning\ with .venv active)
python scripts\prepare_dataset.py
python scripts\train_unsloth.py --epochs 6 --run-name train_6ep

# 2. Merge LoRA adapter into 16-bit weights for vLLM
python scripts\export_model.py --run-dir outputs\runs\train_6ep --export-dir ..\models\finetuned\casper-qwen3-0.6b-6ep

# 3. Start (or restart) the vLLM Docker container serving that exported model
cd ..\serving
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep `
  -e SERVED_MODEL_NAME=casper-0.6b-6ep `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
# (Wait for "Application startup complete", then press Ctrl+C)

# 4. Run unified validation evaluation (saves into outputs/runs/train_6ep/eval/)
cd ..\finetuning
python scripts\eval_val_set.py --run-dir outputs\runs\train_6ep --model casper-0.6b-6ep --concurrency 12
```
