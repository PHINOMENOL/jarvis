"""
core/assistant.py — Central orchestrator for JARVIS.

The Assistant class is the single point of contact between the CLI
and all subsystems (LLM, memory, tools). It follows the conversation
flow defined in the architecture:

    User → Assistant → Choose Tool → Execute Tool → LLM → Response

Dependency injection is used for the LLM provider and memory, making
each component independently testable and swappable.
"""

import asyncio
from typing import AsyncIterator

from rich.console import Console

from config import settings, LLMProvider
from core.logger import get_logger
from core.memory import ConversationMemory
from core.tools import ToolRegistry

logger = get_logger(__name__)
console = Console()


class Assistant:
    """
    JARVIS core assistant.

    Orchestrates the full request/response cycle:
      1. Receive user message
      2. Optionally select and run a tool
      3. Send message + tool result to the LLM
      4. Return / stream the response
      5. Persist the exchange to memory
    """

    def __init__(self) -> None:
        self._memory = ConversationMemory(
            max_turns=settings.memory_max_turns,
            persist_path=settings.memory_file,
        )
        self._tools = ToolRegistry()
        self._llm = self._load_llm()
        logger.info(
            f"Assistant initialised | provider={settings.llm_provider.value} "
            f"model={settings.get_active_model()}"
        )

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def chat(self, user_message: str) -> str:
        """
        Process a user message and return the assistant's response.

        Handles tool dispatch, LLM call, streaming output, and
        memory persistence in one unified flow.

        Args:
            user_message: Raw text from the user.

        Returns:
            The assistant's full response as a string.
        """
        logger.debug(f"User message received: {user_message!r}")

        # ── Step 1: Tool selection (placeholder for Phase 2) ──
        tool_result: str | None = await self._maybe_run_tool(user_message)

        # ── Step 2: Build the prompt context ──────────────────
        augmented_message = self._build_augmented_message(
            user_message, tool_result
        )

        # ── Step 3: Call the LLM ──────────────────────────────
        history = self._memory.get_messages()

        if settings.stream_responses:
            response = await self._stream_response(augmented_message, history)
        else:
            response = await self._llm.complete(augmented_message, history)
            console.print(response)

        # ── Step 4: Persist to memory ─────────────────────────
        if settings.memory_enabled:
            self._memory.add_turn(
                user=user_message,
                assistant=response,
            )

        logger.debug(f"Response: {response[:80]}...")
        return response

    def clear_memory(self) -> None:
        """Clear all conversation history from memory."""
        self._memory.clear()
        logger.info("Conversation memory cleared.")

    def get_history(self) -> list[dict]:
        """Return the current conversation history."""
        return self._memory.get_messages()

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _load_llm(self):
        """
        Dynamically import and return the correct LLM provider instance.

        Using lazy imports here keeps startup fast — only the chosen
        provider's SDK is loaded.
        """
        provider = settings.llm_provider

        if provider == LLMProvider.OLLAMA:
            from llm.ollama import OllamaProvider
            return OllamaProvider()

        if provider == LLMProvider.GEMINI:
            from llm.gemini import GeminiProvider
            return GeminiProvider()

        if provider == LLMProvider.OPENAI:
            from llm.openai import OpenAIProvider
            return OpenAIProvider()

        if provider == LLMProvider.CLAUDE:
            from llm.claude import ClaudeProvider
            return ClaudeProvider()

        raise ValueError(f"Unsupported LLM provider: {provider}")

    async def _maybe_run_tool(self, message: str) -> str | None:
        """
        Determine whether a tool should be invoked for this message.

        Phase 1: Returns None (no tool dispatch yet).
        Phase 2: Will use an intent classifier or keyword matcher.

        Args:
            message: The raw user message.

        Returns:
            Tool output string, or None if no tool was triggered.
        """
        # TODO (Phase 2): Implement intent detection and tool dispatch
        #   e.g. "open terminal" → tools/terminal.py
        #        "write a file"  → tools/file_manager.py
        #        "launch app"    → tools/app_launcher.py
        return None

    def _build_augmented_message(
        self,
        user_message: str,
        tool_result: str | None,
    ) -> str:
        """
        Combine the user message with any tool output.

        When a tool has been executed, its result is injected into
        the message so the LLM can incorporate it into its response.

        Args:
            user_message: Original user input.
            tool_result:  Output from a tool, or None.

        Returns:
            The final message string to send to the LLM.
        """
        if not tool_result:
            return user_message

        return (
            f"{user_message}\n\n"
            f"[Tool Result]\n{tool_result}\n"
            f"[/Tool Result]\n\n"
            f"Please use the tool result above to answer the user's request."
        )

    async def _stream_response(
        self,
        message: str,
        history: list[dict],
    ) -> str:
        """
        Stream LLM tokens to the terminal and collect the full response.

        Tokens are printed as they arrive. The complete response string
        is returned for memory persistence.

        Args:
            message: The final message to send.
            history: Conversation history list.

        Returns:
            The full response string.
        """
        full_response: list[str] = []

        try:
            async for token in self._llm.stream(message, history):
                console.print(token, end="", highlight=False)
                full_response.append(token)
        except NotImplementedError:
            # Provider doesn't support streaming — fall back to complete()
            logger.warning(
                f"Provider '{settings.llm_provider.value}' does not support "
                f"streaming. Falling back to complete()."
            )
            result = await self._llm.complete(message, history)
            console.print(result)
            return result
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            raise

        return "".join(full_response)
