"""Comprehensive PagedAttention, TTFT, Prefix Caching, and Concurrency Benchmark.

Benchmarks the served ``casper-0.6b`` vLLM endpoint across:
1. **Throughput & Latency Percentiles:** Avg, p50, p95, p99 latency, output tok/s,
   and success rate under concurrent load.
2. **Time To First Token (TTFT):** Streaming first-token latency measurement.
3. **Cold vs. Warm Prefix Caching (`--compare-prefix`):** Quantifies speedup from
   vLLM Automatic Prefix Caching (APC) on shared SaaS policy prompts.
4. **Concurrency Sweep (`--sweep`):** Evaluates scaling across ``1, 4, 8, 16`` workers.
5. **Live `/metrics` Polling:** Captures peak GPU KV-cache utilization & queue depth.

Results are also saved to ``serving/benchmark/results/latest_benchmark.{json,md}``.

Example:
    Run default benchmark with TTFT & prefix-cache comparison::

        python benchmark/benchmark_kv_cache.py --profile medium --compare-prefix

    Run full concurrency sweep (1, 4, 8, 16)::

        python benchmark/benchmark_kv_cache.py --sweep
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

# Ensure `serving/` is importable when invoked directly.
_SERVING_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVING_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVING_ROOT))

from lib.config.settings import get_settings
from lib.llm_client import LLMClient
from lib.models import GenerationResult

STRESS_PROFILES: dict[str, tuple[int, int]] = {
    "light": (12, 4),
    "medium": (60, 8),
    "stress": (200, 16),
    "heavy": (400, 24),
}

SHARED_LONG_POLICY = (
    "Upgrades from Starter to Pro take effect immediately with prorated billing. "
    "Downgrades apply at the next billing cycle; Starter is capped at 5 seats and "
    "Pro at 25 seats. Monthly plans cancel at cycle end with no partial refunds. "
    "Annual plans have a 14-day full refund window. Failed payments retry 3 times "
    "over a 7-day grace period. SAML SSO is included on Enterprise plans only. "
    "Workspace Admins can reset 2FA under Settings > Members; sole-Admin lockouts "
    "must be escalated to a human security specialist."
)

SAMPLE_INQUIRIES: tuple[str, ...] = (
    "If I upgrade from Starter to Pro today, when do I get Pro features?",
    "If I cancel my monthly plan today, do I get a partial refund?",
    "We have 24 seats on Pro and want to add 3 more teammates.",
    "My renewal payment failed this morning—will we lose access?",
)


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated throughput, TTFT, latency percentiles, and KV-cache metrics."""

    total_requests: int
    succeeded: int
    failed: int
    concurrency: int
    total_wall_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    ttft_avg_ms: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    aggregate_tok_per_sec: float
    peak_kv_metrics: dict[str, float]


class KVCacheBenchmark:
    """Runs concurrent stress tests, TTFT probes, and prefix-caching comparisons."""

    def __init__(self, client: LLMClient) -> None:
        """Initialize the benchmark with an ``LLMClient``."""
        self.client = client

    def _run_single(
        self, index: int, *, enable_thinking: bool, unique_prefix: bool = False
    ) -> GenerationResult:
        """Execute one policy-grounded request (optionally busting prefix cache)."""
        inquiry = SAMPLE_INQUIRIES[index % len(SAMPLE_INQUIRIES)]
        prefix = f"[req-{uuid.uuid4().hex[:8]}] " if unique_prefix else ""
        return self.client.ask(
            f"{prefix}Business: CloudPulse SaaS\nPolicy: {SHARED_LONG_POLICY}\nCustomer: {inquiry}",
            enable_thinking=enable_thinking,
        )

    def measure_ttft(self, *, enable_thinking: bool, probes: int = 5) -> float:
        """Measure average Time To First Token (ms) using streaming chat."""
        ttfts: list[float] = []
        messages = [
            {"role": "system", "content": "You are a concise support assistant."},
            {
                "role": "user",
                "content": f"Policy: {SHARED_LONG_POLICY}\nCustomer: {SAMPLE_INQUIRIES[0]}",
            },
        ]
        for _ in range(probes):
            t0 = time.perf_counter()
            for _chunk in self.client.stream_chat(
                messages, enable_thinking=enable_thinking
            ):
                ttfts.append((time.perf_counter() - t0) * 1000.0)
                break
        return sum(ttfts) / max(len(ttfts), 1)

    @staticmethod
    def _percentile(sorted_values: list[float], pct: float) -> float:
        """Return the ``pct`` percentile (0..100) from a sorted list."""
        if not sorted_values:
            return 0.0
        idx = int(round((pct / 100.0) * (len(sorted_values) - 1)))
        return sorted_values[idx]

    def _poll_peak_metrics(
        self, stop_event: threading.Event, peaks: dict[str, float]
    ) -> None:
        """Poll ``/metrics`` every 250ms while requests are in flight."""
        while not stop_event.is_set():
            try:
                snap = self.client.fetch_kv_cache_metrics()
                for key, val in snap.items():
                    if val > peaks.get(key, 0.0):
                        peaks[key] = val
            except Exception:
                pass
            stop_event.wait(0.25)

    def run(
        self,
        total_requests: int,
        concurrency: int,
        *,
        enable_thinking: bool = False,
        unique_prefix: bool = False,
    ) -> BenchmarkReport:
        """Execute concurrent requests and record TTFT + peak KV-cache metrics."""
        # Warmup request populates the shared prefix when unique_prefix=False.
        self._run_single(0, enable_thinking=enable_thinking, unique_prefix=unique_prefix)
        ttft_ms = self.measure_ttft(enable_thinking=enable_thinking)

        peaks: dict[str, float] = self.client.fetch_kv_cache_metrics()
        stop_event = threading.Event()
        poller = threading.Thread(
            target=self._poll_peak_metrics, args=(stop_event, peaks), daemon=True
        )
        poller.start()

        results: list[GenerationResult] = []
        failed = 0
        wall_start = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(
                        self._run_single,
                        i,
                        enable_thinking=enable_thinking,
                        unique_prefix=unique_prefix,
                    )
                    for i in range(total_requests)
                ]
                for future in as_completed(futures):
                    try:
                        results.append(future.result())
                    except Exception:
                        failed += 1
        finally:
            stop_event.set()
            poller.join(timeout=2.0)

        wall_seconds = time.perf_counter() - wall_start
        latencies = sorted(r.latency_ms for r in results)
        total_prompt = sum(r.prompt_tokens for r in results)
        total_out = sum(r.completion_tokens for r in results)
        avg_latency = sum(latencies) / max(len(latencies), 1)
        agg_tps = total_out / wall_seconds if wall_seconds > 0 else 0.0

        return BenchmarkReport(
            total_requests=total_requests,
            succeeded=len(results),
            failed=failed,
            concurrency=concurrency,
            total_wall_seconds=wall_seconds,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_out,
            ttft_avg_ms=ttft_ms,
            avg_latency_ms=avg_latency,
            p50_latency_ms=self._percentile(latencies, 50),
            p95_latency_ms=self._percentile(latencies, 95),
            p99_latency_ms=self._percentile(latencies, 99),
            aggregate_tok_per_sec=agg_tps,
            peak_kv_metrics=peaks,
        )


def render_report(report: BenchmarkReport, console: Console, title: str) -> None:
    """Display benchmark results and peak KV-cache metrics in Rich tables."""
    success_pct = (report.succeeded / max(report.total_requests, 1)) * 100.0
    perf_table = Table(title=title)
    perf_table.add_column("Metric", style="cyan")
    perf_table.add_column("Value", justify="right", style="green")
    perf_table.add_row("Requests (ok / total)", f"{report.succeeded} / {report.total_requests} ({success_pct:.1f}%)")
    perf_table.add_row("Concurrency", str(report.concurrency))
    perf_table.add_row("Total wall time (s)", f"{report.total_wall_seconds:.2f}")
    perf_table.add_row("Prompt / Output tokens", f"{report.total_prompt_tokens} / {report.total_completion_tokens}")
    perf_table.add_row("Avg TTFT (ms)", f"{report.ttft_avg_ms:.1f}")
    perf_table.add_row("Avg latency (ms)", f"{report.avg_latency_ms:.1f}")
    perf_table.add_row("p50 / p95 / p99 latency (ms)", f"{report.p50_latency_ms:.1f} / {report.p95_latency_ms:.1f} / {report.p99_latency_ms:.1f}")
    perf_table.add_row("Aggregate throughput (tok/s)", f"{report.aggregate_tok_per_sec:.1f}")
    console.print(perf_table)

    kv_table = Table(title="Peak vLLM KV Cache /metrics Observed During Load")
    kv_table.add_column("Prometheus Metric", style="magenta")
    kv_table.add_column("Peak Value", justify="right", style="yellow")
    for key, val in sorted(report.peak_kv_metrics.items()):
        kv_table.add_row(key, f"{val:.4f}")
    console.print(kv_table)


def save_results(payload: dict[str, Any], console: Console) -> None:
    """Save benchmark outputs to ``serving/benchmark/results/``."""
    out_dir = _SERVING_ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = ["# Casper Serving Benchmark Report\n"]
    for section, data in payload.items():
        if isinstance(data, dict) and "aggregate_tok_per_sec" in data:
            md_lines.append(f"## {section}")
            md_lines.append(
                f"- Requests: {data['succeeded']}/{data['total_requests']} | Concurrency: {data['concurrency']}\n"
                f"- Avg TTFT: {data['ttft_avg_ms']:.1f} ms | Avg Latency: {data['avg_latency_ms']:.1f} ms\n"
                f"- p50/p95/p99: {data['p50_latency_ms']:.1f} / {data['p95_latency_ms']:.1f} / {data['p99_latency_ms']:.1f} ms\n"
                f"- Throughput: {data['aggregate_tok_per_sec']:.1f} tok/s\n"
            )
    md_path = out_dir / "latest_benchmark.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    console.print(f"[green]Saved benchmark results:[/green] {json_path}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the KV cache stress benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark Casper vLLM throughput, TTFT, prefix caching, and KV cache."
    )
    parser.add_argument(
        "--profile",
        choices=tuple(STRESS_PROFILES.keys()),
        default=None,
        help="Preset stress profile (light, medium, stress, heavy).",
    )
    parser.add_argument("--requests", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument(
        "--compare-prefix",
        action="store_true",
        help="Compare cold unique-prefix vs. warm shared-prefix caching speedup.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run concurrency sweep across 1, 4, 8, and 16 workers.",
    )
    parser.add_argument(
        "--with-thinking",
        action="store_true",
        help="Benchmark with Qwen3 thinking mode enabled.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for running the KV cache stress benchmark."""
    args = parse_args()
    console = Console()
    client = LLMClient(get_settings())

    if not client.is_healthy():
        console.print(
            f"[red]vLLM server is not reachable at {client.settings.health_url}[/red]"
        )
        raise SystemExit(1)

    bench = KVCacheBenchmark(client)
    saved: dict[str, Any] = {}

    if args.sweep:
        sweep_table = Table(title="Casper Concurrency Scaling Sweep (40 req/level)")
        sweep_table.add_column("Concurrency", justify="right", style="cyan")
        sweep_table.add_column("Throughput (tok/s)", justify="right", style="green")
        sweep_table.add_column("Avg TTFT (ms)", justify="right")
        sweep_table.add_column("p50 / p95 (ms)", justify="right")
        sweep_table.add_column("Peak GPU KV %", justify="right", style="yellow")

        for conc in (1, 4, 8, 16):
            rep = bench.run(40, conc, enable_thinking=args.with_thinking)
            saved[f"sweep_c{conc}"] = asdict(rep)
            kv_pct = rep.peak_kv_metrics.get("vllm:gpu_cache_usage_perc", 0.0) * 100.0
            sweep_table.add_row(
                str(conc),
                f"{rep.aggregate_tok_per_sec:.1f}",
                f"{rep.ttft_avg_ms:.1f}",
                f"{rep.p50_latency_ms:.1f} / {rep.p95_latency_ms:.1f}",
                f"{kv_pct:.2f}%",
            )
        console.print(sweep_table)
    else:
        default_req, default_conc = STRESS_PROFILES[args.profile or "light"]
        total_requests = args.requests or default_req
        concurrency = args.concurrency or default_conc

        warm = bench.run(
            total_requests=total_requests,
            concurrency=concurrency,
            enable_thinking=args.with_thinking,
            unique_prefix=False,
        )
        render_report(warm, console, "Casper PagedAttention Benchmark (Warm Prefix Cache)")
        saved["warm_prefix"] = asdict(warm)

        if args.compare_prefix:
            cold = bench.run(
                total_requests=total_requests,
                concurrency=concurrency,
                enable_thinking=args.with_thinking,
                unique_prefix=True,
            )
            render_report(cold, console, "Casper PagedAttention Benchmark (Cold / Uncached Prefix)")
            saved["cold_prefix"] = asdict(cold)
            speedup = (
                ((cold.ttft_avg_ms - warm.ttft_avg_ms) / cold.ttft_avg_ms) * 100.0
                if cold.ttft_avg_ms > 0
                else 0.0
            )
            console.print(
                f"[bold green]Prefix Caching TTFT Improvement:[/bold green] {speedup:.1f}% faster first token"
            )

    save_results(saved, console)


if __name__ == "__main__":
    main()
