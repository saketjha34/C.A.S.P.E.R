"""Prepare train.jsonl (2,700) and val.jsonl (300) for Casper QLoRA fine-tuning.

Downloads ``bitext/Bitext-customer-support-llm-chatbot-training-dataset`` from
Hugging Face, mixes curated SaaS policy-grounded & escalation examples, and
writes stratified JSONL splits into ``finetuning/data/processed/``.

Example:
    Run from ``finetuning/``::

        python scripts/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

_FINETUNING_ROOT = Path(__file__).resolve().parents[1]
if str(_FINETUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(_FINETUNING_ROOT))

from lib.config import load_train_config
from lib.dataset_formatter import DatasetBuilder


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Build stratified train/val JSONL datasets for Casper fine-tuning."
    )
    parser.add_argument("--config", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for dataset preparation."""
    args = parse_args()
    console = Console()
    cfg = load_train_config(args.config)
    stats = DatasetBuilder(cfg).build_and_save()

    table = Table(title="Casper Fine-Tuning Dataset Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Total samples", str(stats["total_count"]))
    table.add_row("HF Bitext samples", str(stats["hf_count"]))
    table.add_row("SaaS policy/adversarial samples", str(stats["saas_count"]))
    table.add_row("Train split (90%)", str(stats["train_count"]))
    table.add_row("Validation split (10%)", str(stats["val_count"]))
    console.print(table)
    console.print(f"[green]Train JSONL:[/green] {stats['train_path']}")
    console.print(f"[green]Val JSONL:[/green]   {stats['val_path']}")


if __name__ == "__main__":
    main()
