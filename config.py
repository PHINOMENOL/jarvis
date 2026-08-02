"""
config.py — Centralized configuration for JARVIS.

Loads all settings from environment variables / .env file.
Uses pydantic-settings for type validation and defaults.
Import `settings` from this module anywhere in the codebase.
"""

from enum import Enum
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class LLMProvider(str, Enum):
    """Supported LLM backends."""
    GEMINI = "gemini"
    OPENAI = "openai"
    CLAUDE = "claude"
    OLLAMA = "ollama"


class LogLevel(str, Enum):
    """Valid log levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


# ──────────────────────────────────────────────
# Settings Model
# ──────────────────────────────────────────────

class JarvisSettings(BaseSettings):
    """
    All runtime configuration for JARVIS.
    Values are loaded from environment variables or a .env file.
    Field names map directly to env var names (case-insensitive).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",          # Silently ignore unknown env vars
    )

    # ── Identity ──────────────────────────────
    assistant_name: str = Field(
        default="JARVIS",
        description="Display name shown in the CLI.",
    )
    user_name: str = Field(
        default="Sir",
        description="How JARVIS addresses the user.",
    )

    # ── LLM Provider ─────────────────────────
    llm_provider: LLMProvider = Field(
        default=LLMProvider.OLLAMA,
        description="Which LLM backend to use.",
    )

    # ── API Keys (never hardcoded) ────────────
    gemini_api_key: str = Field(default="", description="Google Gemini API key.")
    openai_api_key: str = Field(default="", description="OpenAI API key.")
    claude_api_key: str = Field(default="", description="Anthropic Claude API key.")

    # ── Model Names ───────────────────────────
    gemini_model: str = Field(default="gemini-1.5-flash")
    openai_model: str = Field(default="gpt-4o-mini")
    claude_model: str = Field(default="claude-sonnet-4-6")
    ollama_model: str = Field(default="phi3:mini")
    ollama_base_url: str = Field(default="http://localhost:11434")

    # ── Generation Parameters ─────────────────
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    system_prompt: str = Field(
        default=(
            "You are JARVIS, a highly intelligent and efficient AI assistant. "
            "You are precise, helpful, and slightly formal — like a trusted advisor. "
            "You are running on Linux and assist your user with technical and general tasks."
        )
    )

    # ── Memory ────────────────────────────────
    memory_enabled: bool = Field(default=True)
    memory_max_turns: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Max conversation turns kept in context.",
    )
    memory_file: Path = Field(
        default=Path("memory/conversation.json"),
        description="Path to persistent conversation log.",
    )

    # ── Logging ───────────────────────────────
    log_level: LogLevel = Field(default=LogLevel.INFO)
    log_file: Path = Field(default=Path("logs/jarvis.log"))
    log_rotation: str = Field(default="10 MB")
    log_retention: str = Field(default="7 days")

    # ── CLI ───────────────────────────────────
    cli_history_file: Path = Field(default=Path(".jarvis_history"))
    stream_responses: bool = Field(
        default=True,
        description="Stream LLM tokens to terminal as they arrive.",
    )

    # ── Retry / Resilience ────────────────────
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_retry_delay: float = Field(default=1.5, description="Base delay (seconds) between retries.")

    # ──────────────────────────────────────────
    # Validators
    # ──────────────────────────────────────────

    @field_validator("memory_file", "log_file", mode="before")
    @classmethod
    def _coerce_path(cls, v: str | Path) -> Path:
        """Ensure path fields are always Path objects."""
        return Path(v)

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def get_active_model(self) -> str:
        """Return the model name for the currently selected provider."""
        model_map = {
            LLMProvider.GEMINI: self.gemini_model,
            LLMProvider.OPENAI: self.openai_model,
            LLMProvider.CLAUDE: self.claude_model,
            LLMProvider.OLLAMA: self.ollama_model,
        }
        return model_map[self.llm_provider]

    def get_active_api_key(self) -> str:
        """Return the API key for the currently selected provider."""
        key_map = {
            LLMProvider.GEMINI: self.gemini_api_key,
            LLMProvider.OPENAI: self.openai_api_key,
            LLMProvider.CLAUDE: self.claude_api_key,
            LLMProvider.OLLAMA: "",  # Local — no key needed
        }
        return key_map[self.llm_provider]

    def validate_provider_ready(self) -> tuple[bool, str]:
        """
        Check whether the selected provider has all required configuration.

        Returns:
            (True, "") if ready, or (False, reason) if not.
        """
        if self.llm_provider == LLMProvider.OLLAMA:
            return True, ""

        key = self.get_active_api_key()
        if not key:
            return False, (
                f"API key for provider '{self.llm_provider.value}' is not set. "
                f"Add it to your .env file."
            )
        return True, ""

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Singleton — import this everywhere
# ──────────────────────────────────────────────

settings = JarvisSettings()
