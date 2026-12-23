"""Structured data models for Casper LLM generation and routing results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


class SupportDecision(BaseModel):
    """Schema enforced by vLLM guided JSON decoding on the serving side.

    Guarantees that ``decision`` can ONLY be ``"escalate"`` or
    ``"not_escalate"``—never an ambiguous free-text guess.
    """

    decision: Literal["escalate", "not_escalate"] = Field(
        description=(
            "Choose 'escalate' ONLY if the policy requires human intervention, "
            "fraud/security handling, legal review, or sole-admin 2FA lockout; "
            "otherwise choose 'not_escalate'."
        )
    )
    reply: str = Field(
        description="Polite, policy-grounded response to send to the customer."
    )


@dataclass(frozen=True)
class ParsedResponse:
    """Separated reasoning and user-facing output extracted from model text."""

    thinking: str
    output: str


@dataclass(frozen=True)
class GenerationResult:
    """Structured response metadata from a chat completion request."""

    text: str
    thinking: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str

    @property
    def tokens_per_second(self) -> float:
        """Compute output generation throughput in tokens per second."""
        if self.latency_ms <= 0 or self.completion_tokens <= 0:
            return 0.0
        return self.completion_tokens / (self.latency_ms / 1000.0)


@dataclass(frozen=True)
class RoutedSupportResult:
    """Result from the Casper support router with guaranteed decision."""

    generation: GenerationResult
    decision: Literal["escalate", "not_escalate"]
    handled_by: Literal["local", "fallback"]
    escalated: bool = False
    escalation_reason: str = ""
