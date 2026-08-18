"""
core/assistant.py — Central orchestrator for JARVIS.
"""

import asyncio
from rich.console import Console
from config import settings, LLMProvider
from core.logger import get_logger
from core.memory import ConversationMemory
from core.tools import ToolRegistry
from core.intent_classifier import classifier
from core.tool_dispatcher import DispatchResult, dispatcher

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

        dispatch_result = await self._maybe_run_tool(user_message)

        # An incomplete request is answered with a question, without ever
        # giving the LLM the chance to invent a target.
        if dispatch_result and dispatch_result.clarification:
            console.print(dispatch_result.clarification)
            if settings.memory_enabled:
                self._memory.add_turn(
                    user=user_message, assistant=dispatch_result.clarification
                )
            return dispatch_result.clarification

        augmented_message = self._build_augmented_message(
            user_message, dispatch_result
        )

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

    async def _maybe_run_tool(self, message: str) -> DispatchResult | None:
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

        return dispatch_result

    def _build_augmented_message(
        self, user_message: str, dispatch_result: DispatchResult | None
    ) -> str:
        if dispatch_result is None:
            return user_message

        fragment = dispatch_result.to_prompt_fragment()
        if not fragment:
            return user_message

        if not dispatch_result.success:
            return (
                f"{user_message}\n\n"
                f"{fragment}\n\n"
                f"The tool failed. Tell the user plainly that the operation did "
                f"not succeed and why. Do not claim it worked, and do not invent "
                f"any values, filenames, or system information."
            )

        return (
            f"{user_message}\n\n"
            f"{fragment}\n\n"
            f"Answer the user using only the measured values in the tool result "
            f"above. Do not add, estimate, or invent any other values."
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
