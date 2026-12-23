"""Visualization utilities for training loss curves and unified validation metrics.

Generates inside each run folder:
1. ``loss_curve.png`` — Train vs. Validation Loss, Val Perplexity, and LR.
2. ``eval/val_metrics.png`` — Unified validation metric bar chart.
3. ``eval/confusion_matrix.png`` — Layer 1 -> Layer 2 escalation 2x2 matrix.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


class MetricsVisualizer:
    """Renders matplotlib/seaborn diagnostic charts for Casper fine-tuning."""

    @staticmethod
    def plot_training_curves(
        trainer_state_path: Path, output_path: Path
    ) -> Path:
        """Plot training loss, validation loss, perplexity, and learning rate."""
        data = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        history: list[dict[str, Any]] = data.get("log_history", [])

        train_steps = [h["step"] for h in history if "loss" in h]
        train_loss = [h["loss"] for h in history if "loss" in h]
        train_lr = [h.get("learning_rate", 0.0) for h in history if "loss" in h]

        eval_steps = [h["step"] for h in history if "eval_loss" in h]
        eval_loss = [h["eval_loss"] for h in history if "eval_loss" in h]
        eval_ppl = [math.exp(min(v, 20.0)) for v in eval_loss]

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

        axes[0].plot(train_steps, train_loss, label="Train Loss", linewidth=2)
        if eval_steps:
            axes[0].plot(
                eval_steps, eval_loss, label="Val Loss", marker="o", linewidth=2
            )
        axes[0].set_title("Train vs. Validation Loss")
        axes[0].set_xlabel("Optimizer Step")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend()

        if eval_steps:
            axes[1].plot(
                eval_steps, eval_ppl, color="#d97706", marker="s", linewidth=2
            )
        axes[1].set_title("Validation Perplexity")
        axes[1].set_xlabel("Optimizer Step")
        axes[1].set_ylabel("Perplexity exp(eval_loss)")

        axes[2].plot(train_steps, train_lr, color="#059669", linewidth=2)
        axes[2].set_title("Learning Rate Schedule")
        axes[2].set_xlabel("Optimizer Step")
        axes[2].set_ylabel("Learning Rate")

        fig.suptitle("Casper (Qwen3-0.6B) Unsloth QLoRA Training", fontsize=13)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path.resolve()

    @staticmethod
    def plot_val_metrics(
        metrics: dict[str, Any], output_path: Path, model_label: str = "casper-0.6b"
    ) -> Path:
        """Render unified validation metric bar chart for a single model."""
        keys = [
            ("policy_compliance_pct", "Policy Compliance"),
            ("escalation_precision_pct", "Escalation Prec"),
            ("escalation_recall_pct", "Escalation Recall"),
            ("escalation_f1_pct", "Escalation F1"),
            ("rouge_l_pct", "ROUGE-L"),
            ("semantic_sim_pct", "Semantic Sim"),
        ]
        labels = [label for _, label in keys]
        vals = [float(metrics.get(k, 0.0)) for k, _ in keys]

        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        bars = ax.bar(labels, vals, color="#2563eb", width=0.55)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"Casper Unified Validation Metrics ({model_label}, n={metrics.get('sample_count', 0)})")
        ax.set_ylim(0, 108)

        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path.resolve()

    @staticmethod
    def plot_confusion_matrix(
        cm: list[list[int]], output_path: Path, model_label: str = "casper-0.6b"
    ) -> Path:
        """Render 2x2 escalation routing confusion matrix."""
        class_names = ["local", "escalate"]
        sns.set_theme(style="white")
        fig, ax = plt.subplots(figsize=(5.5, 4.4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"Escalation Routing Confusion Matrix ({model_label})")
        ax.set_xlabel("Predicted Layer")
        ax.set_ylabel("Expected Layer")

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path.resolve()
