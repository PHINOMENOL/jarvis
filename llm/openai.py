"""
llm/openai.py — OpenAI provider for JARVIS.

Connects to the OpenAI API using the official Python SDK.
Supports both complete() and stream().

Requirements:
  - API key set in .env: OPENAI_API_KEY=sk-...
  - LLM_PROVIDER=openai in .env
  - SDK installed: pip install openai
"""

from typing import AsyncIterator

from openai import AsyncOpenAI
import openai as openai_errors
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from core.logger import get_logger
from llm.base import BaseLLMProvider

logger = get_logger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """
    LLM provider for OpenAI GPT models.

    Uses the standard messages format (system/user/assistant roles)
    which maps directly to JARVIS's internal history format.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = settings.openai_model
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        logger.info(f"OpenAIProvider ready | model={self.model}")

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
        Send a message to OpenAI and return the full response.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Returns:
            The model's complete response as a string.
        """
        self._log_request(message, history)

        messages = self._build_messages(
            message=message,
            history=history,
            system_prompt=settings.system_prompt,
        )

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=settings.max_tokens,
                temperature=settings.temperature,
            )
            result = response.choices[0].message.content or ""
            self._log_response(result)
            return result

        except openai_errors.AuthenticationError:
            raise RuntimeError(
                "Invalid OpenAI API key. Check OPENAI_API_KEY in your .env file."
            )
        except openai_errors.RateLimitError as e:
            logger.warning(f"OpenAI rate limit hit: {e}")
            raise
        except Exception as e:
            logger.error(f"OpenAI request failed: {e}")
            raise

    async def stream(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from OpenAI.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Yields:
            Text chunks as the model generates them.
        """
        self._log_request(message, history)

        messages = self._build_messages(
            message=message,
            history=history,
            system_prompt=settings.system_prompt,
        )

        try:
            async with await self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=settings.max_tokens,
                temperature=settings.temperature,
                stream=True,
            ) as stream:
                async for chunk in stream:
                    token = chunk.choices[0].delta.content
                    if token:
                        yield token

        except openai_errors.AuthenticationError:
            raise RuntimeError(
                "Invalid OpenAI API key. Check OPENAI_API_KEY in your .env file."
            )
        except Exception as e:
            logger.error(f"OpenAI stream failed: {e}")
            raise
