"""
core/settings.py — Runtime settings accessor for JARVIS.

Provides a thin accessor layer on top of the main config so that
internal modules can read and temporarily override settings without
directly importing and mutating the global `settings` object.

This separation follows the Single Responsibility Principle:
  - config.py    → defines and validates settings (source of truth)
  - core/settings.py → provides controlled runtime access/override

Usage:
    from core.settings import runtime
    runtime.set("temperature", 0.9)
    val = runtime.get("temperature")
    runtime.reset()
"""

from typing import Any

from config import JarvisSettings, settings as _global_settings
from core.logger import get_logger

logger = get_logger(__name__)


class RuntimeSettings:
    """
    A thin override layer on top of JarvisSettings.

    Allows temporary per-session overrides of config values without
    touching the .env file. Overrides are lost when the session ends.

    The underlying global settings object is never mutated — overrides
    are stored in a separate dict and checked first on every `get()`.
    """

    def __init__(self, base: JarvisSettings) -> None:
        self._base = base
        self._overrides: dict[str, Any] = {}

    # ──────────────────────────────────────────
    # Core access
    # ──────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """
        Retrieve a setting value.

        Checks runtime overrides first, then falls back to the base
        settings loaded from .env.

        Args:
            key:     The settings field name (e.g. "temperature").
            default: Value returned if the key doesn't exist anywhere.

        Returns:
            The resolved setting value.
        """
        if key in self._overrides:
            return self._overrides[key]

        return getattr(self._base, key, default)

    def set(self, key: str, value: Any) -> None:
        """
        Apply a runtime override for a setting.

        The change is in-memory only and does not modify the .env file.

        Args:
            key:   The settings field name to override.
            value: The new value to use for the rest of the session.

        Raises:
            AttributeError: If `key` is not a valid settings field.
        """
        if not hasattr(self._base, key):
            raise AttributeError(
                f"'{key}' is not a valid JARVIS setting. "
                f"Check config.py for available fields."
            )

        old_value = getattr(self._base, key, None)
        self._overrides[key] = value
        logger.info(f"Runtime override: {key}={value!r} (was {old_value!r})")

    def reset(self, key: str | None = None) -> None:
        """
        Remove runtime overrides.

        Args:
            key: If provided, reset only that key.
                 If None, reset all overrides.
        """
        if key:
            removed = self._overrides.pop(key, None)
            if removed is not None:
                logger.info(f"Runtime override removed: {key}")
        else:
            count = len(self._overrides)
            self._overrides.clear()
            logger.info(f"All {count} runtime overrides cleared.")

    def list_overrides(self) -> dict[str, Any]:
        """Return all currently active runtime overrides."""
        return dict(self._overrides)

    def has_override(self, key: str) -> bool:
        """Check whether a specific key has an active override."""
        return key in self._overrides

    # ──────────────────────────────────────────
    # Convenience passthrough properties
    # ──────────────────────────────────────────
    # These allow `runtime.temperature` style access in addition to
    # `runtime.get("temperature")` — mirrors the base settings API.

    @property
    def temperature(self) -> float:
        return self.get("temperature")

    @property
    def max_tokens(self) -> int:
        return self.get("max_tokens")

    @property
    def llm_provider(self):
        return self.get("llm_provider")

    @property
    def stream_responses(self) -> bool:
        return self.get("stream_responses")

    @property
    def memory_enabled(self) -> bool:
        return self.get("memory_enabled")

    @property
    def system_prompt(self) -> str:
        return self.get("system_prompt")

    def __repr__(self) -> str:
        return (
            f"RuntimeSettings("
            f"overrides={list(self._overrides.keys())}, "
            f"provider={self.llm_provider})"
        )


# ──────────────────────────────────────────────
# Singleton — import this in modules that need
# runtime-mutable settings access
# ──────────────────────────────────────────────

runtime = RuntimeSettings(base=_global_settings)
