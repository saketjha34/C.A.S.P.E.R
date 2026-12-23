"""Pydantic configuration loader for ``finetuning/configs/train_config.yaml``.

Example:
    >>> from lib.config import load_train_config
    >>> cfg = load_train_config()
    >>> print(cfg.training.num_train_epochs, cfg.lora.r)
    2 16
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

FINETUNING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = FINETUNING_ROOT / "configs" / "train_config.yaml"


class ModelConfig(BaseModel):
    """Base model loading configuration."""

    base_model_name: str = "/models/base/Qwen3-0.6B"
    fallback_hf_repo: str = "Qwen/Qwen3-0.6B"
    max_seq_length: int = 1024
    load_in_4bit: bool = True


class LoraConfig(BaseModel):
    """LoRA adapter hyperparameters."""

    r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class DatasetConfig(BaseModel):
    """Dataset mixing and split configuration."""

    hf_dataset_id: str = (
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    )
    hf_sample_count: int = 1500
    saas_sample_count: int = 1500
    val_ratio: float = 0.10
    seed: int = 42
    train_file: str = "data/processed/train.jsonl"
    val_file: str = "data/processed/val.jsonl"


class TrainingHyperparams(BaseModel):
    """SFTTrainer hyperparameters tuned for <= 4.2 GB VRAM on RTX 4050."""

    num_train_epochs: int = 2
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    optim: str = "adamw_8bit"
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 2
    train_on_responses_only: bool = True


class OutputPathsConfig(BaseModel):
    """Output directories and artifact paths."""

    runs_dir: str = "outputs/runs"
    merged_export_dir: str = "../models/finetuned/casper-qwen3-0.6b-v1"


class TrainConfig(BaseModel):
    """Top-level fine-tuning configuration loaded from YAML."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingHyperparams = Field(default_factory=TrainingHyperparams)
    outputs: OutputPathsConfig = Field(default_factory=OutputPathsConfig)

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a path relative to ``finetuning/`` root."""
        path = Path(relative_or_abs)
        return path if path.is_absolute() else (FINETUNING_ROOT / path).resolve()

    def create_run_dir(self, run_name: str | None = None) -> Path:
        """Create a new datetime-stamped run folder under ``outputs/runs/``."""
        runs_root = self.resolve_path(self.outputs.runs_dir)
        stamp = run_name or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = runs_root / stamp
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def get_latest_run_dir(self) -> Path:
        """Return the most recently modified run folder under ``outputs/runs/``."""
        runs_root = self.resolve_path(self.outputs.runs_dir)
        if not runs_root.is_dir():
            raise FileNotFoundError(f"No runs directory found at: {runs_root}")
        candidates = [p for p in runs_root.iterdir() if p.is_dir()]
        if not candidates:
            raise FileNotFoundError(f"No training runs found inside: {runs_root}")
        return max(candidates, key=lambda p: p.stat().st_mtime)

    def resolve_model_source(self) -> str:
        """Return local base model dir if present, else Hugging Face repo ID."""
        local_dir = Path(self.model.base_model_name)
        if local_dir.is_dir() and (local_dir / "config.json").is_file():
            return str(local_dir)
        sibling_models = (
            FINETUNING_ROOT.parent / "models" / "base" / "Qwen3-0.6B"
        )
        if sibling_models.is_dir() and (sibling_models / "config.json").is_file():
            return str(sibling_models)
        return self.model.fallback_hf_repo


def load_train_config(config_path: Path | None = None) -> TrainConfig:
    """Load and validate ``train_config.yaml`` into a ``TrainConfig`` model.

    Args:
        config_path: Optional YAML file path. Defaults to ``configs/train_config.yaml``.

    Returns:
        Validated ``TrainConfig`` instance.
    """
    target = config_path or DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if target.is_file():
        with target.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    return TrainConfig.model_validate(raw)
