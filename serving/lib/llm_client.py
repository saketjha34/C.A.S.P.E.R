"""General-purpose OpenAI-SDK client wrapper for the local vLLM endpoint.

Delegates health/metrics inspection to ``lib.metrics.VLLMMetricsClient`` and
separates ``<think>...</think>`` reasoning from final output via
``lib.thinking.ThinkingParser``.

Example:
    >>> from lib.config.settings import get_settings
    >>> from lib.llm_client import LLMClient
    >>> client = LLMClient(get_settings())
    >>> result = client.ask("Explain PagedAttention in two sentences.")
    >>> print("THINKING:", result.thinking)
    >>> print("OUTPUT:", result.text)
"""

from __future__ import annotations

import time
from typing import Iterator, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from lib.config.settings import ServingSettings, get_settings
from lib.metrics import VLLMMetricsClient
from lib.models import GenerationResult
from lib.thinking import ThinkingParser

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_SYSTEM_PROMPT = "You are a helpful, accurate, and concise AI assistant."


class LLMClient:
    """General-purpose OpenAI-SDK client for a local or remote vLLM server.

    Example:
        >>> client = LLMClient(get_settings())
        >>> assert client.is_healthy()
        >>> res = client.chat([{"role": "user", "content": "Hello!"}])
        >>> print(res.text, f"{res.latency_ms:.1f}ms")
    """

    def __init__(
        self,
        settings: ServingSettings | None = None,
        metrics_client: VLLMMetricsClient | None = None,
    ) -> None:
        """Initialize the OpenAI client with the configured ``resolved_base_url``.

        Args:
            settings: Optional ``ServingSettings``. Loaded from ``serving/.env`` if omitted.
            metrics_client: Optional ``VLLMMetricsClient`` for health and KV metrics.
        """
        self.settings = settings or get_settings()
        self.metrics = metrics_client or VLLMMetricsClient(self.settings)
        self._client = OpenAI(
            base_url=self.settings.resolved_base_url,
            api_key=self.settings.vllm_api_key,
            timeout=self.settings.llm_timeout_seconds,
        )

    def is_healthy(self) -> bool:
        """Check whether the vLLM server ``/health`` endpoint responds HTTP 200."""
        return self.metrics.is_healthy()

    def fetch_kv_cache_metrics(self) -> dict[str, float]:
        """Scrape key PagedAttention KV-cache metrics from vLLM ``/metrics``."""
        return self.metrics.fetch_kv_cache_metrics()

    def list_models(self) -> list[str]:
        """Fetch model IDs currently registered on the vLLM server.

        Returns:
            List of model ID strings.
        """
        models = self._client.models.list()
        return [m.id for m in models.data]

    def _build_extra_body(self, enable_thinking: bool | None) -> dict[str, object]:
        """Build Qwen3 chat-template kwargs to toggle thinking mode."""
        thinking = (
            self.settings.enable_thinking
            if enable_thinking is None
            else enable_thinking
        )
        return {"chat_template_kwargs": {"enable_thinking": thinking}}

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> GenerationResult:
        """Send a non-streaming chat completion request to vLLM.

        Separates ``<think>...</think>`` reasoning (stored in ``result.thinking``)
        from the clean user-facing reply (stored in ``result.text``).

        Args:
            messages: OpenAI-formatted list of ``{"role": ..., "content": ...}`` dicts.
            temperature: Optional override for sampling temperature.
            max_tokens: Optional override for maximum output tokens.
            enable_thinking: Optional override for Qwen3 thinking mode.

        Returns:
            ``GenerationResult`` containing separated ``thinking``, ``text``,
            latency, and token counts.
        """
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.settings.active_served_model_name,
            messages=messages,
            temperature=(
                self.settings.llm_temperature if temperature is None else temperature
            ),
            max_tokens=(
                self.settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
            extra_body=self._build_extra_body(enable_thinking),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        raw_content = response.choices[0].message.content or ""
        parsed = ThinkingParser.parse(raw_content)
        usage = response.usage
        return GenerationResult(
            text=parsed.output,
            thinking=parsed.thinking,
            latency_ms=elapsed_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
        )

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema_model: type[TModel],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[TModel, GenerationResult]:
        """Send a chat request constrained by vLLM guided JSON schema decoding.

        Forces vLLM at the token-sampling level to emit valid JSON matching
        ``schema_model``, guaranteeing exact enum/boolean fields.

        Args:
            messages: OpenAI-formatted conversation history.
            schema_model: Pydantic ``BaseModel`` class defining the JSON schema.
            temperature: Optional sampling temperature override.
            max_tokens: Optional max completion tokens override.

        Returns:
            Tuple of ``(validated_pydantic_instance, GenerationResult)``.
        """
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.settings.active_served_model_name,
            messages=messages,
            temperature=(
                self.settings.llm_temperature if temperature is None else temperature
            ),
            max_tokens=(
                self.settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_model.__name__,
                    "strict": True,
                    "schema": schema_model.model_json_schema(),
                },
            },
            # Guided JSON constrains the first token to '{', so thinking tags must be off.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        raw_json = (response.choices[0].message.content or "").strip()
        parsed_obj = schema_model.model_validate_json(raw_json)
        usage = response.usage
        gen = GenerationResult(
            text=raw_json,
            thinking="",
            latency_ms=elapsed_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
        )
        return parsed_obj, gen

    def ask(
        self,
        prompt: str,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> GenerationResult:
        """Send a single-turn user prompt with an optional system prompt.

        Args:
            prompt: User prompt text.
            system_prompt: System instruction prepended to the conversation.
            temperature: Optional override for sampling temperature.
            max_tokens: Optional override for maximum output tokens.
            enable_thinking: Optional override for Qwen3 thinking mode.

        Returns:
            ``GenerationResult`` with separated ``thinking`` and ``text``.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> Iterator[str]:
        """Stream raw chat completion text chunks from vLLM.

        Args:
            messages: OpenAI-formatted conversation history.
            temperature: Optional override for sampling temperature.
            max_tokens: Optional override for maximum output tokens.
            enable_thinking: Optional override for Qwen3 thinking mode.

        Yields:
            Incremental string deltas as tokens arrive.
        """
        stream = self._client.chat.completions.create(
            model=self.settings.active_served_model_name,
            messages=messages,
            temperature=(
                self.settings.llm_temperature if temperature is None else temperature
            ),
            max_tokens=(
                self.settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
            stream=True,
            extra_body=self._build_extra_body(enable_thinking),
        )
        for event in stream:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                yield delta
