"""
core/assistant.py — Central orchestrator for JARVIS.
"""

import asyncio
from rich.console import Console
from config import settings, LLMProvider
from core.logger import get_logger
from core.memory import ConversationMemory
from core.tools import ToolRegistry
from core.intent_classifier import classifier, Intent
from core.tool_dispatcher import dispatcher

logger = get_logger(__name__)
console = Console()


class Assistant:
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

    async def chat(self, user_message: str) -> str:
        logger.debug(f"User message received: {user_message!r}")

        tool_result: str | None = await self._maybe_run_tool(user_message)

        augmented_message = self._build_augmented_message(user_message, tool_result)

        history = self._memory.get_messages()

        if settings.stream_responses:
            response = await self._stream_response(augmented_message, history)
        else:
            response = await self._llm.complete(augmented_message, history)
            console.print(response)

        if settings.memory_enabled:
            self._memory.add_turn(user=user_message, assistant=response)

        logger.debug(f"Response: {response[:80]}...")
        return response

    def clear_memory(self) -> None:
        self._memory.clear()
        logger.info("Conversation memory cleared.")

    def get_history(self) -> list[dict]:
        return self._memory.get_messages()

    def _load_llm(self):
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
        classification = classifier.classify(message)
        logger.debug(f"Classification: {classification}")

        if not classification.is_tool_intent():
            return None

        console.print(
            f"\n[dim]🔧 Tool detected: [bold]{classification.intent.value}[/bold] "
            f"(confidence: {classification.confidence:.0%})[/dim]"
        )

        dispatch_result = await dispatcher.dispatch(classification)

        if dispatch_result.skipped:
            return None

        return dispatch_result.to_prompt_fragment()

    def _build_augmented_message(self, user_message: str, tool_result: str | None) -> str:
        if not tool_result:
            return user_message
        return (
            f"{user_message}\n\n"
            f"[Tool Result]\n{tool_result}\n"
            f"[/Tool Result]\n\n"
            f"Please use the tool result above to answer the user's request."
        )

    async def _stream_response(self, message: str, history: list[dict]) -> str:
        full_response: list[str] = []
        try:
            async for token in self._llm.stream(message, history):
                console.print(token, end="", highlight=False)
                full_response.append(token)
        except NotImplementedError:
            logger.warning("Streaming not supported, falling back to complete().")
            result = await self._llm.complete(message, history)
            console.print(result)
            return result
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            raise
        return "".join(full_response)
