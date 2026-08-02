"""
llm/ollama.py — Ollama provider for JARVIS.

Connects to a locally running Ollama server (default: localhost:11434).
Supports both complete() and stream() using the official ollama-python SDK.

Requirements:
  - Ollama installed and running: `ollama serve`
  - Model pulled: `ollama pull phi3:mini`
  - SDK installed: `pip install ollama`
"""

from typing import AsyncIterator

import ollama as ollama_sdk
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from core.logger import get_logger
from llm.base import BaseLLMProvider

logger = get_logger(__name__)


class OllamaProvider(BaseLLMProvider):
    """
    LLM provider that talks to a local Ollama instance.

    Uses the async Ollama Python SDK for both single-shot
    completion and token streaming.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = settings.ollama_model
        self.base_url = settings.ollama_base_url

        # Async client pointed at the configured Ollama server
        self._client = ollama_sdk.AsyncClient(host=self.base_url)

        logger.info(
            f"OllamaProvider ready | model={self.model} | url={self.base_url}"
        )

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
        Send a message to Ollama and return the full response.

        Args:
            message: The latest user message.
            history: Prior conversation turns.

        Returns:
            The model's complete response as a string.

        Raises:
            ollama.ResponseError: If the model is unavailable.
            Exception: On network or server errors (retried automatically).
        """
        self._log_request(message, history)

        messages = self._build_messages(
            message=message,
            history=history,
            system_prompt=settings.system_prompt,
        )

        try:
            response = await self._client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": settings.temperature,
                    "num_predict": settings.max_tokens,
                },
            )
            result = response["message"]["content"]
            self._log_response(result)
            return result

        except ollama_sdk.ResponseError as e:
            logger.error(f"Ollama ResponseError: {e.error} (status={e.status_code})")
            if e.status_code == 404:
                raise RuntimeError(
                    f"Model '{self.model}' not found. "
                    f"Run: ollama pull {self.model}"
                ) from e
            raise

        except Exception as e:
            logger.error(f"Ollama request failed: {e}")
            raise

    async def stream(
        self,
        message: str,
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from Ollama as they are generated.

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
            async for chunk in await self._client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": settings.temperature,
                    "num_predict": settings.max_tokens,
                },
            ):
                token = chunk["message"]["content"]
                if token:
                    yield token

        except ollama_sdk.ResponseError as e:
            logger.error(f"Ollama stream error: {e.error}")
            if e.status_code == 404:
                raise RuntimeError(
                    f"Model '{self.model}' not found. "
                    f"Run: ollama pull {self.model}"
                ) from e
            raise

        except Exception as e:
            logger.error(f"Ollama stream failed: {e}")
            raise
