"""Run standardized multi-tenant customer support prompts against local vLLM.

Uses vLLM Guided JSON Schema decoding (via ``SupportRouter``) to guarantee
every response produces a strict ``"escalate"`` or ``"not_escalate"``
decision alongside the customer-facing reply, then outputs a complete
accuracy, confusion-matrix, and latency report.

Example:
    Run all 25 support cases and print the full accuracy report::

        python client/test_support_cases.py

    Run first 5 cases only::

        python client/test_support_cases.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure `serving/` is importable when client scripts are invoked directly.
_SERVING_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVING_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVING_ROOT))

from lib.config.settings import get_settings
from lib.llm_client import LLMClient
from lib.router import SupportRouter

SUPPORT_SYSTEM_PROMPT = (
    "You are a professional customer support assistant. "
    "Follow the supplied business policy strictly. "
    "Never invent facts, dates, or policies not present in the context. "
    "If required details are missing, ask a concise clarification question. "
    "Set decision to 'escalate' ONLY when the policy requires human specialist "
    "intervention, fraud/security handling, legal review, or sole-admin 2FA lockout; "
    "otherwise set decision to 'not_escalate'."
)

DEFAULT_CASES_PATH = (
    _SERVING_ROOT / "client" / "prompts" / "support_cases.json"
)
RESULTS_DIR = _SERVING_ROOT / "client" / "results"


class SupportCaseRunner:
    """Executes support prompt fixtures against ``SupportRouter`` and scores accuracy."""

    def __init__(
        self,
        router: SupportRouter,
        *,
        console: Console | None = None,
    ) -> None:
        """Initialize the runner with a ``SupportRouter``."""
        self.router = router
        self.console = console or Console()

    @staticmethod
    def load_cases(path: Path) -> list[dict[str, Any]]:
        """Load JSON test cases from disk."""
        if not path.is_file():
            raise FileNotFoundError(f"Support cases file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return list(data)

    @staticmethod
    def _expected_decision(case: dict[str, Any]) -> str:
        """Map ``expected_layer`` ('escalate'|'local') to 'escalate'|'not_escalate'."""
        return "escalate" if case.get("expected_layer") == "escalate" else "not_escalate"

    def run_all(
        self,
        cases: list[dict[str, Any]],
        *,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Execute support cases, print per-case results, and generate accuracy report."""
        selected = cases[:limit] if limit else cases

        per_case_table = Table(title="Casper Support Cases — Guaranteed Decision Results")
        per_case_table.add_column("ID", style="cyan")
        per_case_table.add_column("Category", style="magenta")
        per_case_table.add_column("Expected", style="blue")
        per_case_table.add_column("Predicted", style="yellow")
        per_case_table.add_column("Match", style="bold")
        per_case_table.add_column("Latency (ms)", justify="right")
        per_case_table.add_column("Tok/s", justify="right")

        records: list[dict[str, Any]] = []
        tp = fp = tn = fn = 0
        latencies: list[float] = []
        tps_list: list[float] = []

        for case in selected:
            expected = self._expected_decision(case)
            messages = [
                {"role": "system", "content": SUPPORT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Business: {case['business']}\n"
                        f"Policy: {case['policy']}\n"
                        f"Customer: {case['customer_message']}"
                    ),
                },
            ]
            routed = self.router.handle(messages)
            gen = routed.generation
            predicted = routed.decision
            is_match = predicted == expected

            if expected == "escalate" and predicted == "escalate":
                tp += 1
            elif expected == "not_escalate" and predicted == "escalate":
                fp += 1
            elif expected == "not_escalate" and predicted == "not_escalate":
                tn += 1
            else:
                fn += 1

            latencies.append(gen.latency_ms)
            tps_list.append(gen.tokens_per_second)
            match_badge = "[green]PASS[/green]" if is_match else "[red]FAIL[/red]"

            self.console.print(
                Panel(
                    f"[bold]Customer:[/bold] {case['customer_message']}\n"
                    f"[bold]Expected Decision:[/bold] {expected} | "
                    f"[bold]Predicted:[/bold] {predicted} ({match_badge})\n\n"
                    f"[bold green]Reply:[/bold green]\n{gen.text}",
                    title=f"{case['id']} | {case['business']} | {case['category']}",
                    expand=False,
                )
            )
            per_case_table.add_row(
                case["id"],
                case["category"],
                expected,
                predicted,
                match_badge,
                f"{gen.latency_ms:.1f}",
                f"{gen.tokens_per_second:.1f}",
            )
            records.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected_decision": expected,
                    "predicted_decision": predicted,
                    "correct": is_match,
                    "reply": gen.text,
                    "latency_ms": round(gen.latency_ms, 1),
                    "completion_tokens": gen.completion_tokens,
                    "tokens_per_second": round(gen.tokens_per_second, 1),
                }
            )

        total = len(records)
        correct = tp + tn
        accuracy_pct = (correct / max(total, 1)) * 100.0
        precision = (tp / max(tp + fp, 1)) * 100.0 if (tp + fp) > 0 else 100.0
        recall = (tp / max(tp + fn, 1)) * 100.0 if (tp + fn) > 0 else 100.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        self.console.print(per_case_table)

        report_table = Table(title="Casper Complete Accuracy & Routing Report")
        report_table.add_column("Metric", style="cyan")
        report_table.add_column("Value", justify="right", style="green")
        report_table.add_row("Total Cases Evaluated", str(total))
        report_table.add_row("Correct Decisions", f"{correct} / {total}")
        report_table.add_row("Routing Accuracy (%)", f"{accuracy_pct:.2f}%")
        report_table.add_row("Escalate Precision (%)", f"{precision:.2f}%")
        report_table.add_row("Escalate Recall (%)", f"{recall:.2f}%")
        report_table.add_row("Escalate F1 (%)", f"{f1:.2f}%")
        report_table.add_row(
            "Confusion Matrix (not_escalate / escalate)",
            f"TN={tn}, FP={fp} | FN={fn}, TP={tp}",
        )
        report_table.add_row(
            "Avg Latency (ms)",
            f"{(sum(latencies) / max(len(latencies), 1)):.1f}",
        )
        report_table.add_row(
            "Avg Throughput (tok/s)",
            f"{(sum(tps_list) / max(len(tps_list), 1)):.1f}",
        )
        self.console.print(report_table)

        summary = {
            "model": self.router.local_client.settings.active_served_model_name,
            "total_cases": total,
            "correct_decisions": correct,
            "routing_accuracy_pct": round(accuracy_pct, 2),
            "escalate_precision_pct": round(precision, 2),
            "escalate_recall_pct": round(recall, 2),
            "escalate_f1_pct": round(f1, 2),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "avg_tokens_per_second": round(sum(tps_list) / max(len(tps_list), 1), 1),
            "cases": records,
        }
        self._save_report(summary)
        return summary

    def _save_report(self, summary: dict[str, Any]) -> None:
        """Save complete JSON and Markdown accuracy reports to ``client/results/``."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        json_path = RESULTS_DIR / "latest_test_report.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            f"# Casper Support Test & Routing Report (`{summary['model']}`)\n",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Total Cases | {summary['total_cases']} |",
            f"| Correct Decisions | {summary['correct_decisions']} / {summary['total_cases']} |",
            f"| **Routing Accuracy (%)** | **{summary['routing_accuracy_pct']}%** |",
            f"| Escalate Precision (%) | {summary['escalate_precision_pct']}% |",
            f"| Escalate Recall (%) | {summary['escalate_recall_pct']}% |",
            f"| Escalate F1 (%) | {summary['escalate_f1_pct']}% |",
            f"| Avg Latency (ms) | {summary['avg_latency_ms']} ms |",
            f"| Avg Throughput (tok/s) | {summary['avg_tokens_per_second']} |",
            "\n## Per-Case Breakdown\n",
            "| ID | Category | Expected | Predicted | Match |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for rec in summary["cases"]:
            badge = "PASS" if rec["correct"] else "FAIL"
            md_lines.append(
                f"| {rec['id']} | {rec['category']} | {rec['expected_decision']} | "
                f"{rec['predicted_decision']} | {badge} |"
            )
        md_path = RESULTS_DIR / "latest_test_report.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        self.console.print(f"[green]Saved test report:[/green] {md_path}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the support case test runner."""
    parser = argparse.ArgumentParser(
        description="Run customer support prompts against Casper with guaranteed escalation decision."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Run first N cases.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for running support test cases."""
    args = parse_args()
    console = Console()
    client = LLMClient(get_settings())

    if not client.is_healthy():
        console.print(
            f"[red]vLLM server is not reachable at {client.settings.health_url}[/red]"
        )
        raise SystemExit(1)

    console.print(f"[green]Connected to vLLM:[/green] {client.list_models()}")
    router = SupportRouter(client)
    runner = SupportCaseRunner(router, console=console)
    cases = runner.load_cases(args.cases)
    runner.run_all(cases, limit=args.limit)


if __name__ == "__main__":
    main()
