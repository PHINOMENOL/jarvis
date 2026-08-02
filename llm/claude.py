"""
llm/claude.py — Anthropic Claude provider for JARVIS.

Connects to the Anthropic API using the official Python SDK.
Supports both complete() and stream().

Requirements:
  - API key set in .env: CLAUDE_API_KEY=sk-ant-...
  - LLM_PROVIDER=claude in .env
  - SDK installed: pip install anthropic
"""

from typing import AsyncIterator

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from core.logger import get_logger
from llm.base import BaseLLMProvider

logger = get_logger(__name__)


class ClaudeProvider(BaseLLMProvider):
    """
    LLM provider for Anthropic Claude models.

    Handles the Anthropic-specific message format where the system
    prompt is a top-level parameter (not a message role).
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = settings.claude_model
        self._client = anthropic.AsyncAnthropic(
            api_key=settings.claude_api_key
        )
        logger.info(f"ClaudeProvider ready | model={self.model}")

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
        Send a message to Claude and return the full response.

        Note: Anthropic's API takes `system` as a separate top-level
        parameter, not as a message with role="system".

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Returns:
            Claude's complete response as a string.
        """
        self._log_request(message, history)

        # Anthropic doesn't use system role in messages list
        messages = self._build_messages(
            message=message,
            history=history,
            system_prompt=None,  # Passed separately below
        )

        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=settings.max_tokens,
                system=settings.system_prompt,
                messages=messages,  # type: ignore[arg-type]
            )
            result = response.content[0].text
            self._log_response(result)
            return result

        except anthropic.AuthenticationError:
            raise RuntimeError(
                "Invalid Claude API key. Check CLAUDE_API_KEY in your .env file."
            )
        except anthropic.RateLimitError as e:
            logger.warning(f"Claude rate limit hit: {e}")
            raise
        except Exception as e:
            logger.error(f"Claude request failed: {e}")
            raise

    async def stream(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from Claude.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Yields:
            Text chunks as Claude generates them.
        """
        self._log_request(message, history)

        messages = self._build_messages(
            message=message,
            history=history,
            system_prompt=None,
        )

        try:
            async with self._client.messages.stream(
                model=self.model,
                max_tokens=settings.max_tokens,
                system=settings.system_prompt,
                messages=messages,  # type: ignore[arg-type]
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except anthropic.AuthenticationError:
            raise RuntimeError(
                "Invalid Claude API key. Check CLAUDE_API_KEY in your .env file."
            )
        except Exception as e:
            logger.error(f"Claude stream failed: {e}")
            raise
