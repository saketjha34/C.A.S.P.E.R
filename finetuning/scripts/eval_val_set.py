"""Unified validation evaluator for fine-tuned Casper models.

Evaluates the served fine-tuned model (default: ``casper-0.6b``) on ``val.jsonl``
via vLLM and saves all predictions, unified metrics, markdown report, and charts
directly inside the run's ``eval/`` directory (``outputs/runs/<id>/eval/``).

Example:
    Evaluate against the latest run folder::

        python scripts/eval_val_set.py

    Evaluate into a specific run folder::

        python scripts/eval_val_set.py --run-dir outputs/runs/2026-12-20_11-35-00
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI
from rich.console import Console
from rich.table import Table

_FINETUNING_ROOT = Path(__file__).resolve().parents[1]
if str(_FINETUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(_FINETUNING_ROOT))

from lib.config import load_train_config
from lib.eval_metrics import ValidationEvaluator, strip_thinking
from lib.visualizer import MetricsVisualizer


def load_val_rows(val_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load validation JSONL rows from disk."""
    rows: list[dict[str, Any]] = []
    with val_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def run_vllm_inference(
    rows: list[dict[str, Any]],
    *,
    base_url: str,
    model_name: str,
    concurrency: int,
    enable_thinking: bool,
) -> list[dict[str, Any]]:
    """Run concurrent OpenAI-SDK inference on ``val.jsonl`` with live ETA."""
    client = OpenAI(base_url=base_url, api_key="local-dev", timeout=60.0)
    total = len(rows)
    start_all = time.perf_counter()

    def _infer_one(row: dict[str, Any]) -> dict[str, Any]:
        msgs = row["messages"][:2]
        ref = row["messages"][2]["content"]
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_name,
            messages=msgs,
            temperature=0.2,
            max_tokens=512 if enable_thinking else 256,
            extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = resp.choices[0].message.content or ""
        usage = resp.usage
        return {
            "id": row["id"],
            "category": row["category"],
            "expected_layer": row["expected_layer"],
            "rule_check": row["rule_check"],
            "prompt": msgs[1]["content"],
            "reference": ref,
            "prediction": raw_text,
            "clean_prediction": strip_thinking(raw_text),
            "latency_ms": elapsed_ms,
            "completion_tokens": usage.completion_tokens if usage else 0,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_infer_one, r) for r in rows]
        for idx, fut in enumerate(as_completed(futures), start=1):
            records.append(fut.result())
            if idx % 25 == 0 or idx == total:
                elapsed = time.perf_counter() - start_all
                eta = (elapsed / idx) * (total - idx)
                print(
                    f"[{model_name}] {idx}/{total} completed | "
                    f"elapsed={elapsed:.1f}s | eta={eta:.1f}s"
                )
    return records


def save_eval_outputs(
    records: list[dict[str, Any]],
    eval_dir: Path,
    model_name: str,
    console: Console,
) -> dict[str, Any]:
    """Compute unified metrics, generate charts, and save JSON/MD reports."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics = ValidationEvaluator().evaluate(records)

    MetricsVisualizer.plot_val_metrics(
        metrics, eval_dir / "val_metrics.png", model_label=model_name
    )
    MetricsVisualizer.plot_confusion_matrix(
        metrics["confusion_matrix"],
        eval_dir / "confusion_matrix.png",
        model_label=model_name,
    )

    table = Table(title=f"Casper Unified Validation Metrics ({model_name})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    rows = [
        ("Samples Evaluated", "sample_count", ""),
        ("Policy Compliance (%)", "policy_compliance_pct", "%"),
        ("Refusal Failure Rate (%)", "refusal_failure_pct", "%"),
        ("Escalation Precision (%)", "escalation_precision_pct", "%"),
        ("Escalation Recall (%)", "escalation_recall_pct", "%"),
        ("Escalation F1 (%)", "escalation_f1_pct", "%"),
        ("ROUGE-L (%)", "rouge_l_pct", "%"),
        ("Semantic Similarity (%)", "semantic_sim_pct", "%"),
        ("Avg Latency (ms)", "avg_latency_ms", "ms"),
        ("p95 Latency (ms)", "p95_latency_ms", "ms"),
        ("Avg Output Tokens", "avg_output_tokens", ""),
    ]
    md_lines = [
        f"# Casper Validation Report (`{model_name}`)\n",
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for label, key, unit in rows:
        val = metrics[key]
        table.add_row(label, f"{val}{unit}")
        md_lines.append(f"| {label} | {val}{unit} |")

    console.print(table)
    (eval_dir / "eval_report.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (eval_dir / "eval_report.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    console.print(f"[green]Saved unified eval artifacts in:[/green] {eval_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for unified validation evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned Casper model on val.jsonl into outputs/runs/<id>/eval/."
    )
    parser.add_argument("--model", default="casper-0.6b", help="Served vLLM model name.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--run-dir", type=Path, default=None, help="Target run folder.")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-thinking", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for unified validation evaluation."""
    args = parse_args()
    console = Console()
    cfg = load_train_config()
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir is not None
        else cfg.get_latest_run_dir()
    )
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    val_path = cfg.resolve_path(cfg.dataset.val_file)
    val_rows = load_val_rows(val_path, limit=args.limit)
    records = run_vllm_inference(
        val_rows,
        base_url=args.base_url,
        model_name=args.model,
        concurrency=args.concurrency,
        enable_thinking=not args.no_thinking,
    )

    pred_file = eval_dir / "predictions.jsonl"
    with pred_file.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    console.print(f"[green]Saved predictions:[/green] {pred_file}")

    save_eval_outputs(records, eval_dir, args.model, console)


if __name__ == "__main__":
    main()
