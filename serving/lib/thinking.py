"""Utilities for separating Qwen3 ``<think>...</think>`` reasoning from output.

Example:
    >>> from lib.thinking import ThinkingParser
    >>> parsed = ThinkingParser.parse("<think>18 > 15, so deny.</think>Sorry, our window is 15 days.")
    >>> parsed.thinking
    '18 > 15, so deny.'
    >>> parsed.output
    'Sorry, our window is 15 days.'
"""

from __future__ import annotations

import re

from lib.models import ParsedResponse

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class ThinkingParser:
    """Extracts ``<think>...</think>`` reasoning separately from final output."""

    @staticmethod
    def parse(raw_text: str) -> ParsedResponse:
        """Split raw model text into separated ``thinking`` and ``output`` strings.

        Handles complete ``<think>...</think>`` blocks as well as truncated
        responses where ``<think>`` opened without a closing ``</think>``.

        Args:
            raw_text: Raw completion string returned by the LLM.

        Returns:
            ``ParsedResponse`` with ``thinking`` and clean ``output``.

        Example:
            >>> res = ThinkingParser.parse("<think>Check limit.</think>Upgrade to Pro.")
            >>> res.output
            'Upgrade to Pro.'
        """
        if not raw_text:
            return ParsedResponse(thinking="", output="")

        matches = _THINK_BLOCK_RE.findall(raw_text)
        if matches:
            thinking = "\n".join(m.strip() for m in matches if m.strip())
            output = _THINK_BLOCK_RE.sub("", raw_text).strip()
            return ParsedResponse(thinking=thinking, output=output)

        # Handle truncated output where </think> was cut off by max_tokens.
        if "<think>" in raw_text:
            before, after = raw_text.split("<think>", 1)
            return ParsedResponse(thinking=after.strip(), output=before.strip())

        return ParsedResponse(thinking="", output=raw_text.strip())
