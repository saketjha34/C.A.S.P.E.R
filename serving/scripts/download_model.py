"""Hugging Face safetensors & tokenizer downloader for local vLLM serving.

Downloads ``Qwen/Qwen3-0.6B`` weights (``model.safetensors``) and its
tokenizer/config files into ``models/base/Qwen3-0.6B/`` so the Dockerized
vLLM server can start completely offline.

Example:
    Download the default ``Qwen/Qwen3-0.6B`` model::

        python scripts/download_model.py

    Download a different repository into ``models/base/``::

        python scripts/download_model.py --repo-id Qwen/Qwen3-0.6B --profile base
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

# Ensure `serving/` is importable when script is invoked directly.
_SERVING_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVING_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVING_ROOT))

from lib.config.settings import get_settings

# Apply HF_TOKEN and HF_ENDPOINT from serving/.env before importing huggingface_hub.
_settings = get_settings()
if _settings.hf_endpoint and not os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = _settings.hf_endpoint
if _settings.hf_token and not os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _settings.hf_token

from huggingface_hub import hf_hub_download

# Exact files required by vLLM for Qwen3-0.6B offline serving (avoids repo_info API).
MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
)


@dataclass(frozen=True)
class ModelDownloadConfig:
    """Configuration for downloading a Hugging Face model directory locally.

    Attributes:
        repo_id: Hugging Face repository ID (e.g. ``Qwen/Qwen3-0.6B``).
        models_root: Host-side ``models/`` root directory.
        profile: Subfolder under ``models_root`` (``base`` or ``finetuned``).
        token: Optional Hugging Face access token.

    Example:
        >>> cfg = ModelDownloadConfig(
        ...     repo_id="Qwen/Qwen3-0.6B",
        ...     models_root=Path("../models"),
        ...     profile="base",
        ... )
    """

    repo_id: str
    models_root: Path
    profile: str = "base"
    token: str | None = None

    @property
    def target_dir(self) -> Path:
        """Return the local directory where the model files are saved."""
        repo_folder = self.repo_id.rsplit("/", 1)[-1]
        return self.models_root / self.profile / repo_folder


class ModelDownloader:
    """Downloads and verifies Hugging Face safetensors and tokenizer assets.

    Example:
        >>> downloader = ModelDownloader(cfg)
        >>> model_dir = downloader.download_all()
        >>> print((model_dir / "model.safetensors").is_file())
        True
    """

    def __init__(self, config: ModelDownloadConfig) -> None:
        """Initialize the downloader with a ``ModelDownloadConfig`` instance.

        Args:
            config: Validated download configuration.
        """
        self.config = config

    def _download_file_direct(self, filename: str, dest: Path) -> None:
        """Fallback streaming HTTP download via ``requests`` if Hub client resets."""
        endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{endpoint}/{self.config.repo_id}/resolve/main/{filename}"
        headers = (
            {"Authorization": f"Bearer {self.config.token}"}
            if self.config.token
            else {}
        )
        with requests.get(
            url, headers=headers, stream=True, timeout=120, allow_redirects=True
        ) as resp:
            resp.raise_for_status()
            with dest.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)

    def download_all(self, files: Iterable[str] = MODEL_FILES) -> Path:
        """Download all required model, config, and tokenizer files.

        Skips files that already exist and are non-empty on disk.

        Args:
            files: Filenames to fetch from ``repo_id``.

        Returns:
            Absolute ``Path`` to the populated local model directory.

        Raises:
            FileNotFoundError: If ``config.json`` or ``model.safetensors`` is missing.
        """
        target_dir = self.config.target_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for filename in files:
            dest = target_dir / filename
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            print(f"Downloading {filename}...")
            try:
                hf_hub_download(
                    repo_id=self.config.repo_id,
                    filename=filename,
                    local_dir=str(target_dir),
                    token=self.config.token,
                )
            except Exception:
                self._download_file_direct(filename, dest)

        self.verify_artifacts(target_dir)
        return target_dir.resolve()

    @staticmethod
    def verify_artifacts(model_dir: Path) -> None:
        """Validate that essential config, tokenizer, and weights exist.

        Args:
            model_dir: Path to the downloaded model directory.

        Raises:
            FileNotFoundError: If any required artifact is missing or empty.
        """
        required = ("config.json", "tokenizer_config.json", "model.safetensors")
        for name in required:
            artifact = model_dir / name
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty model file: {artifact}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments using Pydantic Settings defaults."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Download Hugging Face model weights and tokenizer for vLLM."
    )
    parser.add_argument("--repo-id", default=settings.base_hf_repo)
    parser.add_argument("--models-root", type=Path, default=settings.local_models_root)
    parser.add_argument(
        "--profile", choices=("base", "finetuned"), default="base"
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for downloading model artifacts."""
    args = parse_args()
    settings = get_settings()
    config = ModelDownloadConfig(
        repo_id=args.repo_id,
        models_root=args.models_root,
        profile=args.profile,
        token=settings.hf_token or None,
    )
    model_dir = ModelDownloader(config).download_all()
    weights_mb = (model_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Model ready: {model_dir} (weights: {weights_mb:.1f} MB)")


if __name__ == "__main__":
    main()
