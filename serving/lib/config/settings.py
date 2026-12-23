"""Pydantic Settings configuration for Casper local vLLM serving.

Loads all serving, KV-cache, and client configuration from ``serving/.env``
while providing safe, documented default values for every variable.

Example:
    >>> from lib.config.settings import get_settings
    >>> settings = get_settings()
    >>> print(settings.model_path, settings.served_model_name, settings.resolved_base_url)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVING_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = SERVING_ROOT.parent
SERVING_ENV_FILE = SERVING_ROOT / ".env"


class ServingSettings(BaseSettings):
    """Unified settings for fine-tuned vLLM serving, KV cache, and OpenAI client."""

    model_config = SettingsConfigDict(
        env_file=str(SERVING_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -------------------------------------------------------------------------
    # Fine-Tuned Model Settings
    # -------------------------------------------------------------------------
    model_path: str = Field(
        default="/models/finetuned/casper-qwen3-0.6b-6ep",
        description="Container path to the fine-tuned merged model directory.",
    )
    served_model_name: str = Field(
        default="casper-0.6b",
        description="OpenAI model alias exposed by vLLM.",
    )
    dtype: str = Field(
        default="auto",
        description="vLLM compute dtype ('auto', 'float16', or 'bfloat16').",
    )
    base_hf_repo: str = Field(
        default="Qwen/Qwen3-0.6B",
        description="Hugging Face repo used by download_model.py for base weights.",
    )

    # -------------------------------------------------------------------------
    # Server Network Settings
    # -------------------------------------------------------------------------
    vllm_host: str = Field(default="0.0.0.0", description="Bind host inside container.")
    vllm_port: int = Field(default=8000, ge=1, le=65535, description="Server port.")

    # -------------------------------------------------------------------------
    # PagedAttention & Custom KV Cache Settings
    # -------------------------------------------------------------------------
    kv_block_size: int = Field(default=16, description="Tokens per KV block.")
    kv_cache_dtype: str = Field(default="auto", description="KV cache precision.")
    gpu_memory_utilization: float = Field(default=0.75, gt=0.1, le=0.98)
    enable_prefix_caching: bool = Field(default=True)
    enable_chunked_prefill: bool = Field(default=True)
    max_num_seqs: int = Field(default=16, ge=1)
    max_num_batched_tokens: int = Field(default=2048, ge=64)
    max_model_len: int = Field(default=4096, ge=128)

    # -------------------------------------------------------------------------
    # OpenAI-SDK Client Settings
    # -------------------------------------------------------------------------
    vllm_base_url: str = Field(default="")
    vllm_api_key: str = Field(default="local-dev")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=512, ge=1)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    enable_thinking: bool = Field(default=True)

    # -------------------------------------------------------------------------
    # Layer 2 Frontier Fallback Agent Settings (Optional)
    # -------------------------------------------------------------------------
    fallback_enabled: bool = Field(default=False)
    fallback_base_url: str = Field(default="https://api.openai.com/v1")
    fallback_api_key: str = Field(default="")
    fallback_model: str = Field(default="gpt-4o")

    # -------------------------------------------------------------------------
    # Hugging Face Credentials & Mirror
    # -------------------------------------------------------------------------
    hf_token: str = Field(default="")
    hf_endpoint: str = Field(default="")

    @property
    def active_model_path(self) -> str:
        """Return the active fine-tuned model path."""
        return self.model_path

    @property
    def active_served_model_name(self) -> str:
        """Return the active served model alias."""
        return self.served_model_name

    @property
    def resolved_base_url(self) -> str:
        """Resolve the OpenAI-compatible ``base_url`` for client calls."""
        return self.vllm_base_url or f"http://localhost:{self.vllm_port}/v1"

    @property
    def health_url(self) -> str:
        """Return the vLLM ``/health`` URL derived from ``resolved_base_url``."""
        root = self.resolved_base_url.removesuffix("/v1").rstrip("/")
        return f"{root}/health"

    @property
    def metrics_url(self) -> str:
        """Return the Prometheus ``/metrics`` URL derived from ``resolved_base_url``."""
        root = self.resolved_base_url.removesuffix("/v1").rstrip("/")
        return f"{root}/metrics"

    @property
    def local_models_root(self) -> Path:
        """Return the host-side ``models`` directory."""
        return REPO_ROOT / "models"


@lru_cache(maxsize=1)
def get_settings() -> ServingSettings:
    """Return a cached ``ServingSettings`` instance loaded from ``serving/.env``."""
    return ServingSettings()
