"""Two-tier customer support router with 100% guaranteed escalation decision.

Uses vLLM's Guided JSON Schema decoding (``SupportDecision``) on the serving
side so every response is mathematically constrained to emit:
- ``decision``: strictly ``"escalate"`` or ``"not_escalate"``
- ``reply``: clean customer-facing answer
"""

from __future__ import annotations

import time

from openai import OpenAI

from lib.config.settings import ServingSettings, get_settings
from lib.llm_client import LLMClient
from lib.models import GenerationResult, RoutedSupportResult, SupportDecision


class FallbackAgent:
    """Layer 2 OpenAI-compatible frontier agent for escalated queries."""

    def __init__(self, settings: ServingSettings) -> None:
        """Initialize the Layer 2 frontier client from ``ServingSettings``."""
        self.settings = settings
        self._client = (
            OpenAI(
                base_url=settings.fallback_base_url,
                api_key=settings.fallback_api_key,
                timeout=settings.llm_timeout_seconds,
            )
            if self.is_configured
            else None
        )

    @property
    def is_configured(self) -> bool:
        """Return ``True`` when Layer 2 fallback is enabled with an API key."""
        return bool(
            getattr(self.settings, "fallback_enabled", False)
            and getattr(self.settings, "fallback_api_key", "")
        )

    def reply(self, messages: list[dict[str, str]]) -> GenerationResult:
        """Generate a Layer 2 response using the configured frontier model."""
        if self._client is None:
            raise RuntimeError("FallbackAgent is not configured.")

        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.settings.fallback_model,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        choice = response.choices[0].message.content or ""
        usage = response.usage
        return GenerationResult(
            text=choice.strip(),
            thinking="",
            latency_ms=elapsed_ms,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
        )


class SupportRouter:
    """Routes queries through Layer 1 (local vLLM) using guaranteed JSON schema."""

    def __init__(
        self,
        local_client: LLMClient,
        fallback_agent: FallbackAgent | None = None,
    ) -> None:
        """Initialize the router with Layer 1 and optional Layer 2 agents."""
        self.local_client = local_client
        self.fallback_agent = fallback_agent or FallbackAgent(local_client.settings)

    def handle(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> RoutedSupportResult:
        """Process a conversation with guaranteed ``escalate`` / ``not_escalate`` decision."""
        structured, raw_gen = self.local_client.chat_structured(
            messages,
            SupportDecision,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        clean_gen = GenerationResult(
            text=structured.reply.strip(),
            thinking="",
            latency_ms=raw_gen.latency_ms,
            prompt_tokens=raw_gen.prompt_tokens,
            completion_tokens=raw_gen.completion_tokens,
            model=raw_gen.model,
        )
        should_escalate = structured.decision == "escalate"

        if should_escalate and self.fallback_agent.is_configured:
            fallback_result = self.fallback_agent.reply(messages)
            return RoutedSupportResult(
                generation=fallback_result,
                decision="escalate",
                handled_by="fallback",
                escalated=True,
                escalation_reason="guided_json_decision:escalate",
            )

        return RoutedSupportResult(
            generation=clean_gen,
            decision=structured.decision,
            handled_by="local",
            escalated=should_escalate,
            escalation_reason=(
                "guided_json_decision:escalate" if should_escalate else ""
            ),
        )
