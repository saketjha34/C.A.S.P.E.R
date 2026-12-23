"""Interactive terminal chat client for testing local Qwen3-0.6B responses.

Uses Qwen3 thinking mode ON by default and displays **Thinking** and **Output**
strictly separated so reasoning never clutters the final assistant answer.

Example:
    Start interactive chat (thinking ON by default, separated from output)::

        python client/cli_chat.py

    Hide the thinking section and show only clean output::

        python client/cli_chat.py --hide-thinking
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

# Ensure `serving/` is importable when client scripts are invoked directly.
_SERVING_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVING_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVING_ROOT))

from lib.config.settings import get_settings
from lib.llm_client import DEFAULT_SYSTEM_PROMPT, LLMClient


class InteractiveChatSession:
    """Stateful multi-turn terminal chat session backed by ``LLMClient``.

    Example:
        >>> session = InteractiveChatSession(LLMClient(get_settings()))
        >>> session.send_turn("Hello!")
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        show_thinking: bool = True,
        console: Console | None = None,
    ) -> None:
        """Initialize the chat session with an optional system prompt.

        Args:
            client: Connected ``LLMClient``.
            system_prompt: System instruction prepended to the session.
            show_thinking: Whether to display separated thinking before output.
            console: Optional ``rich.console.Console`` for terminal output.
        """
        self.client = client
        self.show_thinking = show_thinking
        self.console = console or Console()
        self.enable_thinking = client.settings.enable_thinking
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]

    def send_turn(self, user_input: str) -> str:
        """Send a user message, render separated thinking/output, and save history.

        Args:
            user_input: User message text.

        Returns:
            Clean assistant output string (without thinking tags).
        """
        self.messages.append({"role": "user", "content": user_input})
        result = self.client.chat(
            self.messages, enable_thinking=self.enable_thinking
        )

        if self.show_thinking and result.thinking:
            self.console.print(f"[dim yellow]Thinking:[/dim yellow] [dim]{result.thinking}[/dim]")
        self.console.print(f"[bold green]Assistant:[/bold green] {result.text}")
        self.console.print(
            f"[dim]({result.latency_ms:.0f} ms | {result.completion_tokens} tok | {result.tokens_per_second:.1f} tok/s)[/dim]"
        )

        self.messages.append({"role": "assistant", "content": result.text})
        return result.text

    def run_loop(self) -> None:
        """Run the interactive read-eval-print loop until ``exit`` or ``quit``."""
        mode = "ON" if self.enable_thinking else "OFF"
        self.console.print(
            f"[cyan]Casper CLI Chat[/cyan] (thinking: [bold]{mode}[/bold] | "
            "commands: [bold]/think[/bold], [bold]/hide[/bold], [bold]/exit[/bold])"
        )
        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue
            if user_input.lower() in {"/exit", "exit", "quit", "/quit"}:
                break
            if user_input.lower() == "/think":
                self.enable_thinking = not self.enable_thinking
                state = "ON" if self.enable_thinking else "OFF"
                self.console.print(f"[yellow]Thinking mode is now {state}[/yellow]")
                continue
            if user_input.lower() == "/hide":
                self.show_thinking = not self.show_thinking
                state = "visible" if self.show_thinking else "hidden"
                self.console.print(f"[yellow]Thinking display is now {state}[/yellow]")
                continue

            self.send_turn(user_input)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the interactive chat session."""
    parser = argparse.ArgumentParser(
        description="Interactive terminal chat against local vLLM endpoint."
    )
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--hide-thinking",
        action="store_true",
        help="Hide the separated thinking block and show only clean output.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for interactive chat."""
    args = parse_args()
    console = Console()
    client = LLMClient(get_settings())

    if not client.is_healthy():
        console.print(
            f"[red]vLLM server is not reachable at {client.settings.health_url}[/red]"
        )
        raise SystemExit(1)

    session = InteractiveChatSession(
        client,
        system_prompt=args.system_prompt,
        show_thinking=not args.hide_thinking,
        console=console,
    )
    session.run_loop()


if __name__ == "__main__":
    main()
