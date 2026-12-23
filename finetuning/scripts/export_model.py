"""Merge trained LoRA adapter with Qwen3-0.6B and export 16-bit safetensors.

Reads ``lora_adapter/`` from the specified ``--run-dir`` (or the latest run
under ``outputs/runs/``) and exports merged weights into
``../models/finetuned/casper-qwen3-0.6b-v1/`` for vLLM serving.

Example:
    Export the latest run::

        python scripts/export_model.py

    Export a specific run folder::

        python scripts/export_model.py --run-dir outputs/runs/2026-12-20_11-35-00
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Disable Unsloth HF telemetry ping (uses Unix SIGALRM, unsupported on Windows).
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

from unsloth import FastLanguageModel

_FINETUNING_ROOT = Path(__file__).resolve().parents[1]
if str(_FINETUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(_FINETUNING_ROOT))

from lib.config import load_train_config


def export_merged_model(
    lora_dir: Path, export_dir: Path, max_seq_length: int
) -> Path:
    """Load a saved LoRA adapter and export merged 16-bit safetensors for vLLM."""
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {lora_dir}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(lora_dir),
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(
        str(export_dir),
        tokenizer,
        save_method="merged_16bit",
    )
    return export_dir.resolve()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model export."""
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter from a run folder and export 16-bit weights for vLLM."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run folder under outputs/runs/. Defaults to the latest run.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional target directory for merged weights (defaults to train_config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for exporting merged weights."""
    args = parse_args()
    cfg = load_train_config(args.config)
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir is not None
        else cfg.get_latest_run_dir()
    )
    lora_dir = run_dir / "lora_adapter"
    export_dir = (
        args.export_dir.resolve()
        if args.export_dir is not None
        else cfg.resolve_path(cfg.outputs.merged_export_dir)
    )

    print(f"Exporting LoRA from run: {run_dir}")
    out = export_merged_model(lora_dir, export_dir, cfg.model.max_seq_length)
    print(f"Merged 16-bit model exported for vLLM: {out}")


if __name__ == "__main__":
    main()
