"""
llm/base.py — Abstract base class for all JARVIS LLM providers.

Every provider (Ollama, Gemini, OpenAI, Claude) must inherit from
BaseLLMProvider and implement the two core methods:
  - complete()  → single-shot response
  - stream()    → async token-by-token generator

This enforces a consistent interface so the Assistant never needs
to know which provider is active.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator

from core.logger import get_logger

logger = get_logger(__name__)


class BaseLLMProvider(ABC):
    """
    Abstract base for all LLM provider implementations.

    Subclasses must implement `complete()` and `stream()`.
    The `chat()` convenience method calls `complete()` by default.
    """

    def __init__(self) -> None:
        self.provider_name: str = self.__class__.__name__
        logger.debug(f"LLM provider initialised: {self.provider_name}")

    # ──────────────────────────────────────────
    # Abstract interface
    # ──────────────────────────────────────────

    @abstractmethod
    async def complete(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> str:
        """
        Send a message and return the full response as a string.

        Args:
            message: The latest user message.
            history: Prior conversation turns as
                     [{"role": "user"|"assistant", "content": "..."}].

        Returns:
            The assistant's complete response string.
        """
        ...

    @abstractmethod
    async def stream(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Send a message and yield response tokens as they arrive.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Yields:
            Individual text tokens/chunks from the LLM.
        """
        ...

    # ──────────────────────────────────────────
    # Shared helpers
    # ──────────────────────────────────────────

    def _build_messages(
        self,
        message: str,
        history: list[dict] | None,
        system_prompt: str | None = None,
    ) -> list[dict]:
        """
        Assemble the full messages list for the LLM API call.

        Prepends the system prompt (if any), appends conversation
        history, then adds the latest user message.

        Args:
            message:       The current user message.
            history:       Previous conversation turns.
            system_prompt: Optional system instruction string.

        Returns:
            A list of role/content dicts ready for the LLM API.
        """
        messages: list[dict] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": message})
        return messages

    def _log_request(self, message: str, history: list[dict] | None) -> None:
        """Log an outgoing LLM request at DEBUG level."""
        turns = len(history) // 2 if history else 0
        logger.debug(
            f"[{self.provider_name}] request | "
            f"history_turns={turns} | "
            f"message={message[:80]!r}"
        )

    def _log_response(self, response: str) -> None:
        """Log an incoming LLM response at DEBUG level."""
        logger.debug(
            f"[{self.provider_name}] response | "
            f"length={len(response)} chars | "
            f"preview={response[:80]!r}"
        )
