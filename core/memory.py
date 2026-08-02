"""
core/memory.py — Conversation memory manager for JARVIS.

Handles short-term (in-memory) and long-term (JSON file) storage
of conversation history. Memory is formatted as the standard
[{"role": "user"|"assistant", "content": "..."}] list that all
major LLM APIs accept directly.

Design decisions:
  - Sliding window: oldest turns are dropped when max_turns is exceeded.
  - Persistence is optional and controlled by settings.memory_enabled.
  - File I/O errors never crash the assistant — they are logged and skipped.
"""

import json
from pathlib import Path
from datetime import datetime

from core.logger import get_logger

logger = get_logger(__name__)


class ConversationMemory:
    """
    Manages the conversation history for a JARVIS session.

    Stores messages as a list of role/content dicts compatible with
    OpenAI, Anthropic, Gemini, and Ollama message formats.

    Attributes:
        max_turns:    Maximum number of user/assistant exchange pairs to keep.
        persist_path: File path for JSON persistence (optional).
    """

    def __init__(
        self,
        max_turns: int = 20,
        persist_path: Path | None = None,
    ) -> None:
        self.max_turns = max_turns
        self.persist_path = persist_path
        self._messages: list[dict] = []  # [{role, content}, ...]
        self._metadata: list[dict] = []  # [{timestamp, ...}, ...] parallel list

        if persist_path:
            self._load()

        logger.debug(
            f"ConversationMemory ready | max_turns={max_turns} "
            f"persist={persist_path is not None} "
            f"loaded={len(self._messages)} messages"
        )

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def add_turn(self, user: str, assistant: str) -> None:
        """
        Append a user/assistant exchange to memory.

        Enforces the sliding window: if the number of turns exceeds
        max_turns, the oldest exchange (2 messages) is removed.

        Args:
            user:      The user's message text.
            assistant: The assistant's response text.
        """
        now = datetime.utcnow().isoformat()

        self._messages.append({"role": "user", "content": user})
        self._metadata.append({"timestamp": now})

        self._messages.append({"role": "assistant", "content": assistant})
        self._metadata.append({"timestamp": now})

        # Enforce sliding window (each turn = 2 messages)
        max_messages = self.max_turns * 2
        if len(self._messages) > max_messages:
            dropped = len(self._messages) - max_messages
            self._messages = self._messages[dropped:]
            self._metadata = self._metadata[dropped:]
            logger.debug(f"Memory trimmed: dropped {dropped} old messages.")

        self._save()

    def get_messages(self) -> list[dict]:
        """
        Return the conversation history in LLM-ready format.

        Returns:
            List of {"role": ..., "content": ...} dicts.
        """
        return list(self._messages)

    def clear(self) -> None:
        """Wipe all in-memory history and delete the persistence file."""
        self._messages.clear()
        self._metadata.clear()

        if self.persist_path and self.persist_path.exists():
            try:
                self.persist_path.unlink()
                logger.info(f"Memory file deleted: {self.persist_path}")
            except OSError as e:
                logger.warning(f"Could not delete memory file: {e}")

        logger.info("Conversation memory cleared.")

    def __len__(self) -> int:
        """Return the number of individual messages in memory."""
        return len(self._messages)

    def turn_count(self) -> int:
        """Return the number of complete user/assistant exchanges."""
        return len(self._messages) // 2

    def summary(self) -> str:
        """Return a one-line human-readable summary of memory state."""
        return (
            f"{self.turn_count()} turns in memory "
            f"({len(self._messages)} messages, "
            f"max {self.max_turns} turns)"
        )

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def _save(self) -> None:
        """
        Persist the current conversation to a JSON file.

        Saves both messages and metadata. Errors are logged but do
        not interrupt the conversation.
        """
        if not self.persist_path:
            return

        try:
            payload = {
                "version": 1,
                "saved_at": datetime.utcnow().isoformat(),
                "turns": self.turn_count(),
                "messages": [
                    {**msg, **meta}
                    for msg, meta in zip(self._messages, self._metadata)
                ],
            }
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except (OSError, TypeError) as e:
            logger.warning(f"Could not save memory to {self.persist_path}: {e}")

    def _load(self) -> None:
        """
        Load conversation history from the JSON persistence file.

        Silently skips if the file doesn't exist or is malformed.
        """
        if not self.persist_path or not self.persist_path.exists():
            return

        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
            messages = raw.get("messages", [])

            for entry in messages:
                # Separate the LLM-facing fields from metadata
                self._messages.append({
                    "role": entry["role"],
                    "content": entry["content"],
                })
                self._metadata.append({
                    "timestamp": entry.get("timestamp", ""),
                })

            logger.info(
                f"Loaded {len(self._messages)} messages from {self.persist_path}"
            )
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning(
                f"Could not load memory from {self.persist_path}: {e}. "
                f"Starting fresh."
            )
            self._messages.clear()
            self._metadata.clear()
