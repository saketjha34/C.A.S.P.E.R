# First-Time Repository Setup (`CASPER`)

This guide walks through setting up **CASPER** from scratch after cloning the GitHub repository.  
Model weights (`models/`) are intentionally excluded from Git via `.gitignore` (only `models/.gitkeep`, `models/base/.gitkeep`, and `models/finetuned/.gitkeep` are tracked to preserve the directory structure).

---

## 1. Prerequisites

| Tool | Purpose | Install / Verify |
| :--- | :--- | :--- |
| **Git** | Clone & version control | `git --version` |
| **`uv`** | Fast Python 3.11 + CUDA dependency manager (`pyproject.toml`) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` (or `pip install uv`) |
| **NVIDIA Driver + CUDA 12.4+** | GPU fine-tuning & Docker GPU serving | `nvidia-smi` |
| **Docker Desktop (WSL2 + GPU)** | Runs the `casper` vLLM inference container | `docker --version` |

---

## 2. Clone the Repository

```powershell
git clone https://github.com/<your-username>/CASPER.git
cd CASPER
```

Verify the `models/` skeleton exists:
- `models/base/` (base `Qwen/Qwen3-0.6B` weights will be downloaded here)
- `models/finetuned/` (merged 16-bit fine-tuned checkpoints will be exported here)

---

## 3. Set Up `serving/` Environment (`uv`)

`serving/pyproject.toml` and `serving/.python-version` pin **Python 3.11**.

```powershell
cd serving
uv sync
```
*(Optional: if you also want `langchain-openai` installed in `serving/.venv`, run `uv sync --extra langchain`.)*

### Configure `serving/.env` & Download Base Model (`Qwen/Qwen3-0.6B`)
```powershell
Copy-Item .env.example .env
```
Open `serving\.env` and optionally set:
- `HF_TOKEN`: Your Hugging Face read token (`https://huggingface.co/settings/tokens`) for faster downloads.
- `HF_ENDPOINT`: Optional mirror (e.g. `https://hf-mirror.com`) if `huggingface.co` resets connections.

Download `Qwen/Qwen3-0.6B` into `models/base/Qwen3-0.6B/`:
```powershell
uv run python scripts\download_model.py
```

### Build the `casper` vLLM Docker Image
```powershell
docker build -t casper .
```

---

## 4. Set Up `finetuning/` Environment (`uv` + CUDA 12.4)

`finetuning/pyproject.toml` pins **Python 3.11** and routes `torch==2.6.0` + `torchvision==0.21.0` to the **CUDA 12.4** PyTorch index automatically.

```powershell
cd ..\finetuning
uv sync
```

### Prepare Dataset, Fine-Tune & Export for Serving
```powershell
# 1. Build train.jsonl (2,707) & val.jsonl (293)
uv run python scripts\prepare_dataset.py

# 2. Fine-tune Qwen3-0.6B with 4-bit QLoRA (6 epochs)
uv run python scripts\train_unsloth.py --epochs 6 --run-name train_6ep

# 3. Merge LoRA adapter into 16-bit weights under ../models/finetuned/casper-qwen3-0.6b-6ep
uv run python scripts\export_model.py --run-dir outputs\runs\train_6ep --export-dir ..\models\finetuned\casper-qwen3-0.6b-6ep
```

---

## 5. Start Serving & Verify

```powershell
cd ..\serving
docker rm -f casper 2>$null
docker run -d --name casper --gpus all -p 8000:8000 `
  -e MODEL_PATH=/models/finetuned/casper-qwen3-0.6b-6ep `
  -e SERVED_MODEL_NAME=casper-0.6b-6ep `
  -v "${PWD}\..\models:/models" casper
docker logs -f casper
```
Wait for `Application startup complete`, press `Ctrl+C`, then run:

```powershell
$env:SERVED_MODEL_NAME="casper-0.6b-6ep"

# 1. Verify 25/25 structured routing accuracy
uv run python client\test_support_cases.py

# 2. Run PagedAttention concurrency sweep benchmark
uv run python benchmark\benchmark_kv_cache.py --sweep
```

*(Note: If you want to test the **Base** model before fine-tuning, pass `-e MODEL_PATH=/models/base/Qwen3-0.6B -e SERVED_MODEL_NAME=qwen3-0.6b-base` in `docker run`.)*
