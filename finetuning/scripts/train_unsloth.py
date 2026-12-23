"""Unsloth 4-bit QLoRA fine-tuning script for Casper (Qwen/Qwen3-0.6B).

Creates a datetime-stamped run directory under ``outputs/runs/<timestamp>/``
containing ``checkpoints/``, ``lora_adapter/``, ``loss_curve.png``,
``training_summary.json``, and (after evaluation) ``eval/``.

Example:
    Run default 2 epochs::

        python scripts/train_unsloth.py

    Run 10 epochs with a custom run name::

        python scripts/train_unsloth.py --epochs 10 --run-name exp_10ep

    Resume an interrupted run::

        python scripts/train_unsloth.py --resume outputs/runs/2026-12-20_11-35-00
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Disable Unsloth HF telemetry ping (uses Unix SIGALRM, unsupported on Windows).
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
# Avoid Windows FxGraphCache / TritonBundler WinError 5 & MAX_PATH issues; run eager CUDA kernels.
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
# Prevent PyTorch CUDA caching allocator fragmentation on 6 GB Windows WDDM GPUs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

_FINETUNING_ROOT = Path(__file__).resolve().parents[1]
if str(_FINETUNING_ROOT) not in sys.path:
    sys.path.insert(0, str(_FINETUNING_ROOT))

from lib.callbacks import LiveTelemetryCallback
from lib.config import TrainConfig, load_train_config
from lib.visualizer import MetricsVisualizer


class UnslothFineTuner:
    """Orchestrates 4-bit QLoRA fine-tuning into a self-contained run folder."""

    def __init__(self, config: TrainConfig) -> None:
        """Initialize the trainer with a validated ``TrainConfig``."""
        self.config = config

    @staticmethod
    def _format_dataset(dataset: Any, tokenizer: Any) -> Any:
        """Apply the Qwen3 chat template to ``messages`` rows."""

        def _apply_template(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
            texts = [
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                for msgs in batch["messages"]
            ]
            return {"text": texts}

        return dataset.map(_apply_template, batched=True)

    def run(
        self,
        *,
        epochs: int | None = None,
        run_name: str | None = None,
        resume_dir: Path | None = None,
        init_from_run: Path | None = None,
        max_steps: int = -1,
    ) -> Path:
        """Load model, train inside ``outputs/runs/<id>/``, and save artifacts."""
        run_dir = (
            resume_dir.resolve()
            if resume_dir is not None
            else self.config.create_run_dir(run_name)
        )
        checkpoints_dir = run_dir / "checkpoints"
        lora_dir = run_dir / "lora_adapter"
        summary_path = run_dir / "training_summary.json"
        loss_curve_path = run_dir / "loss_curve.png"

        print(f"[Casper Train] Run directory: {run_dir}")
        if init_from_run is not None:
            prev_lora = init_from_run.resolve() / "lora_adapter"
            if not prev_lora.is_dir():
                raise FileNotFoundError(
                    f"Previous LoRA adapter not found at: {prev_lora}"
                )
            print(f"Continuing training from previous LoRA weights: {prev_lora}")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(prev_lora),
                max_seq_length=self.config.model.max_seq_length,
                dtype=None,
                load_in_4bit=self.config.model.load_in_4bit,
            )
            tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")
            FastLanguageModel.for_training(model)
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad_(True)
        else:
            model_source = self.config.resolve_model_source()
            print(f"Loading base model: {model_source}")

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_source,
                max_seq_length=self.config.model.max_seq_length,
                dtype=None,
                load_in_4bit=self.config.model.load_in_4bit,
            )
            tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

            model = FastLanguageModel.get_peft_model(
                model,
                r=self.config.lora.r,
                target_modules=self.config.lora.target_modules,
                lora_alpha=self.config.lora.lora_alpha,
                lora_dropout=self.config.lora.lora_dropout,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=self.config.dataset.seed,
            )

        train_path = self.config.resolve_path(self.config.dataset.train_file)
        val_path = self.config.resolve_path(self.config.dataset.val_file)
        raw_ds = load_dataset(
            "json",
            data_files={"train": str(train_path), "validation": str(val_path)},
        )
        train_ds = self._format_dataset(raw_ds["train"], tokenizer)
        val_ds = self._format_dataset(raw_ds["validation"], tokenizer)

        telemetry_cb = LiveTelemetryCallback(summary_path=summary_path)
        t_cfg = self.config.training

        resume_ckpt: str | None = None
        resumed_epochs: int | None = None
        if resume_dir is not None and checkpoints_dir.is_dir():
            last_ckpt = get_last_checkpoint(str(checkpoints_dir))
            if last_ckpt:
                resume_ckpt = last_ckpt
                state_json = Path(last_ckpt) / "trainer_state.json"
                if state_json.is_file():
                    state_data = json.loads(state_json.read_text(encoding="utf-8"))
                    if "num_train_epochs" in state_data:
                        resumed_epochs = int(state_data["num_train_epochs"])

        num_epochs = (
            epochs
            if epochs is not None
            else (resumed_epochs if resumed_epochs is not None else t_cfg.num_train_epochs)
        )

        sft_args = SFTConfig(
            output_dir=str(checkpoints_dir),
            dataset_text_field="text",
            dataset_num_proc=1,
            dataloader_num_workers=0,
            group_by_length=True,
            max_seq_length=self.config.model.max_seq_length,
            per_device_train_batch_size=t_cfg.per_device_train_batch_size,
            per_device_eval_batch_size=t_cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=t_cfg.gradient_accumulation_steps,
            num_train_epochs=num_epochs,
            max_steps=max_steps,
            learning_rate=t_cfg.learning_rate,
            lr_scheduler_type=t_cfg.lr_scheduler_type,
            warmup_ratio=t_cfg.warmup_ratio,
            weight_decay=t_cfg.weight_decay,
            optim=t_cfg.optim,
            logging_steps=t_cfg.logging_steps,
            eval_strategy="steps",
            eval_steps=t_cfg.eval_steps,
            save_strategy="steps",
            save_steps=t_cfg.save_steps,
            save_total_limit=t_cfg.save_total_limit,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            bf16=True,
            report_to="none",
            seed=self.config.dataset.seed,
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=sft_args,
            callbacks=[telemetry_cb],
        )

        if t_cfg.train_on_responses_only:
            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
                num_proc=1,
            )

        if resume_ckpt:
            print(f"[Casper Train] Resuming from checkpoint: {resume_ckpt} (target epochs: {num_epochs})")

        trainer.train(resume_from_checkpoint=resume_ckpt)

        lora_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(lora_dir))
        tokenizer.save_pretrained(str(lora_dir))
        trainer.save_state()

        state_file = checkpoints_dir / "trainer_state.json"
        if state_file.is_file():
            MetricsVisualizer.plot_training_curves(state_file, loss_curve_path)
            print(f"Saved loss curve: {loss_curve_path}")

        print(f"Saved LoRA adapter: {lora_dir}")
        return run_dir


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Unsloth training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-0.6B with Unsloth 4-bit QLoRA into outputs/runs/<timestamp>/."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count (e.g. 10).")
    parser.add_argument("--run-name", type=str, default=None, help="Optional custom run folder name.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing run folder to resume from its latest checkpoint.",
    )
    parser.add_argument(
        "--init-from-run",
        type=Path,
        default=None,
        help="Initialize weights from a completed run's lora_adapter/ and train more epochs in a new run folder.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional step cap (e.g. --max-steps 2 for a quick smoke test).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training."""
    args = parse_args()
    cfg = load_train_config(args.config)
    UnslothFineTuner(cfg).run(
        epochs=args.epochs,
        run_name=args.run_name,
        resume_dir=args.resume,
        init_from_run=args.init_from_run,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
