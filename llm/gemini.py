"""
llm/gemini.py — Google Gemini provider for JARVIS.

Connects to the Gemini API using the google-generativeai SDK.
Supports both complete() and stream().

Requirements:
  - API key set in .env: GEMINI_API_KEY=...
  - LLM_PROVIDER=gemini in .env
  - SDK installed: pip install google-generativeai
"""

from typing import AsyncIterator
import asyncio

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from core.logger import get_logger
from llm.base import BaseLLMProvider

logger = get_logger(__name__)


class GeminiProvider(BaseLLMProvider):
    """
    LLM provider for Google Gemini models.

    Gemini uses a different history format (role: "user"/"model")
    and a separate system_instruction parameter.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model_name = settings.gemini_model

        genai.configure(api_key=settings.gemini_api_key)

        self._model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=settings.system_prompt,
            generation_config=genai.GenerationConfig(
                max_output_tokens=settings.max_tokens,
                temperature=settings.temperature,
            ),
        )
        logger.info(f"GeminiProvider ready | model={self.model_name}")

    # ──────────────────────────────────────────
    # BaseLLMProvider interface
    # ──────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(settings.llm_max_retries),
        wait=wait_exponential(multiplier=settings.llm_retry_delay, min=1, max=10),
        reraise=True,
    )
    async def complete(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> str:
        """
        Send a message to Gemini and return the full response.

        Args:
            message: The latest user message.
            history: Prior conversation turns (role/content format).

        Returns:
            Gemini's complete response as a string.
        """
        self._log_request(message, history)

        gemini_history = self._convert_history(history)

        try:
            chat = self._model.start_chat(history=gemini_history)
            # Gemini SDK is sync — run in executor to keep async
            response = await asyncio.get_event_loop().run_in_executor(
                None, lambda: chat.send_message(message)
            )
            result = response.text
            self._log_response(result)
            return result

        except Exception as e:
            logger.error(f"Gemini request failed: {e}")
            raise

    async def stream(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from Gemini.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Yields:
            Text chunks as Gemini generates them.
        """
        self._log_request(message, history)

        gemini_history = self._convert_history(history)

        try:
            chat = self._model.start_chat(history=gemini_history)
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: chat.send_message(message, stream=True),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text

        except Exception as e:
            logger.error(f"Gemini stream failed: {e}")
            raise

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _convert_history(self, history: list[dict] | None) -> list[dict]:
        """
        Convert standard role/content history to Gemini format.

        Gemini uses "model" instead of "assistant" for the AI role,
        and wraps content in a "parts" list.

        Args:
            history: Standard [{"role": ..., "content": ...}] list.

        Returns:
            Gemini-compatible history list.
        """
        if not history:
            return []

        converted = []
        for msg in history:
            role = "model" if msg["role"] == "assistant" else "user"
            converted.append({
                "role": role,
                "parts": [{"text": msg["content"]}],
            })
        return converted
