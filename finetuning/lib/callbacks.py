"""Live ETA, loss, perplexity, and GPU VRAM telemetry callback for SFTTrainer.

Example:
    >>> from pathlib import Path
    >>> from lib.callbacks import LiveTelemetryCallback
    >>> cb = LiveTelemetryCallback(Path("outputs/training_summary.json"))
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


def _format_duration(seconds: float) -> str:
    """Format seconds into ``MMm SSs`` or ``HHh MMm SSs``."""
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {rem:02d}s"
    return f"{mins:02d}m {rem:02d}s"


class LiveTelemetryCallback(TrainerCallback):
    """Logs step ETA, train/eval loss, perplexity, and peak CUDA VRAM."""

    def __init__(self, summary_path: Path) -> None:
        """Initialize the callback with the output path for ``training_summary.json``."""
        self.summary_path = summary_path
        self._start_time: float = 0.0
        self._start_step: int = 0
        self._peak_vram_gb: float = 0.0
        self.history: list[dict[str, Any]] = []

    @staticmethod
    def _current_vram_gb() -> tuple[float, float]:
        """Return ``(allocated_gb, peak_allocated_gb)`` on CUDA if available."""
        if not torch.cuda.is_available():
            return 0.0, 0.0
        alloc = torch.cuda.memory_allocated() / (1024**3)
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        return alloc, peak

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Reset CUDA peak memory stats and start timer."""
        self._start_time = time.perf_counter()
        self._start_step = int(state.global_step)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(
            f"[Casper Train] Starting {args.num_train_epochs} epochs "
            f"({state.max_steps} total optimizer steps)..."
        )

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Print live step progress, ETA remaining, loss, and VRAM usage."""
        if not logs or state.global_step <= 0 or state.max_steps <= 0:
            return

        elapsed = time.perf_counter() - self._start_time
        steps_done = max(1, int(state.global_step) - self._start_step)
        sec_per_step = elapsed / steps_done
        eta_sec = sec_per_step * max(0, state.max_steps - state.global_step)
        alloc_gb, peak_gb = self._current_vram_gb()
        self._peak_vram_gb = max(self._peak_vram_gb, peak_gb)

        entry: dict[str, Any] = {
            "step": state.global_step,
            "epoch": round(float(state.epoch or 0.0), 3),
            "elapsed_sec": round(elapsed, 2),
            "eta_sec": round(eta_sec, 2),
            "vram_alloc_gb": round(alloc_gb, 3),
            "vram_peak_gb": round(self._peak_vram_gb, 3),
        }
        entry.update(logs)
        self.history.append(entry)

        if "eval_loss" in logs:
            ppl = math.exp(min(float(logs["eval_loss"]), 20.0))
            print(
                f"[EVAL] step={state.global_step}/{state.max_steps} | "
                f"eval_loss={logs['eval_loss']:.4f} | ppl={ppl:.2f} | "
                f"elapsed={_format_duration(elapsed)} | eta={_format_duration(eta_sec)} | "
                f"peak_vram={self._peak_vram_gb:.2f} GB"
            )
        elif "loss" in logs:
            lr = logs.get("learning_rate", 0.0)
            print(
                f"[TRAIN] step={state.global_step}/{state.max_steps} | "
                f"loss={logs['loss']:.4f} | lr={lr:.2e} | "
                f"elapsed={_format_duration(elapsed)} | eta={_format_duration(eta_sec)} | "
                f"vram={alloc_gb:.2f}/{self._peak_vram_gb:.2f} GB"
            )

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Periodically release fragmented CUDA cache on 6 GB WDDM GPUs."""
        if state.global_step > 0 and state.global_step % 25 == 0 and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Release eval buffers immediately after validation passes."""
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Persist final training runtime and VRAM summary to JSON."""
        total_sec = time.perf_counter() - self._start_time
        _, peak_gb = self._current_vram_gb()
        self._peak_vram_gb = max(self._peak_vram_gb, peak_gb)

        eval_losses = [
            e["eval_loss"] for e in self.history if "eval_loss" in e
        ]
        train_losses = [e["loss"] for e in self.history if "loss" in e]
        summary = {
            "total_steps": state.global_step,
            "epochs": args.num_train_epochs,
            "total_runtime_sec": round(total_sec, 2),
            "total_runtime_human": _format_duration(total_sec),
            "peak_vram_gb": round(self._peak_vram_gb, 3),
            "final_train_loss": round(train_losses[-1], 4) if train_losses else None,
            "best_eval_loss": round(min(eval_losses), 4) if eval_losses else None,
            "best_eval_perplexity": (
                round(math.exp(min(min(eval_losses), 20.0)), 3)
                if eval_losses
                else None
            ),
        }
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"[Casper Train] Finished in {_format_duration(total_sec)} | "
            f"Peak VRAM: {self._peak_vram_gb:.2f} GB"
        )
