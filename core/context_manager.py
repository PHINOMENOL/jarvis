"""
core/context_manager.py — Session context tracker for JARVIS.

Tracks runtime state that persists across conversations:
  - Current working directory
  - Recently opened/modified files
  - Active project
  - Current LLM provider
  - Previous tool outputs
  - Session history

Context is saved to JSON and reloaded on next startup.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_CONTEXT_FILE = Path.home() / ".jarvis_context.json"
MAX_RECENT_FILES     = 20
MAX_TOOL_OUTPUTS     = 50


# ──────────────────────────────────────────────
# Context dataclass
# ──────────────────────────────────────────────

@dataclass
class JarvisContext:
    """
    All persistent context for a JARVIS session.

    Attributes:
        cwd:             Current working directory.
        recent_files:    Recently accessed file paths.
        active_project:  Name/path of the active project.
        provider:        Current LLM provider name.
        model:           Current LLM model name.
        tool_outputs:    Recent tool execution outputs.
        session_count:   Number of sessions started.
        last_seen:       ISO timestamp of last session.
        custom:          Free-form key-value store for plugins.
    """
    cwd:            str             = ""
    recent_files:   list[str]       = field(default_factory=list)
    active_project: str             = ""
    provider:       str             = ""
    model:          str             = ""
    tool_outputs:   list[dict]      = field(default_factory=list)
    session_count:  int             = 0
    last_seen:      str             = ""
    custom:         dict[str, Any]  = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "JarvisContext":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


# ──────────────────────────────────────────────
# Context Manager
# ──────────────────────────────────────────────

class ContextManager:
    """
    Manages JARVIS session context with JSON persistence.

    Provides a clean API for reading and updating context
    fields, with automatic save-on-change behavior.
    """

    def __init__(self, context_file: Path | None = None) -> None:
        self._file    = context_file or DEFAULT_CONTEXT_FILE
        self._context = JarvisContext()
        self._load()
        self._init_session()
        logger.info(
            f"ContextManager ready | cwd={self._context.cwd} "
            f"session={self._context.session_count}"
        )

    # ──────────────────────────────────────────
    # Properties
    # ──────────────────────────────────────────

    @property
    def cwd(self) -> str:
        return self._context.cwd or str(Path.home())

    @property
    def recent_files(self) -> list[str]:
        return list(self._context.recent_files)

    @property
    def active_project(self) -> str:
        return self._context.active_project

    @property
    def provider(self) -> str:
        return self._context.provider

    @property
    def model(self) -> str:
        return self._context.model

    @property
    def tool_outputs(self) -> list[dict]:
        return list(self._context.tool_outputs)

    @property
    def session_count(self) -> int:
        return self._context.session_count

    # ──────────────────────────────────────────
    # Setters
    # ──────────────────────────────────────────

    def set_cwd(self, path: str) -> None:
        """Update the current working directory."""
        resolved = str(Path(path).expanduser().resolve())
        self._context.cwd = resolved
        logger.debug(f"Context cwd → {resolved}")
        self._save()

    def set_provider(self, provider: str, model: str = "") -> None:
        """Update the active LLM provider and model."""
        self._context.provider = provider
        self._context.model    = model
        logger.debug(f"Context provider → {provider}/{model}")
        self._save()

    def set_active_project(self, project: str) -> None:
        """Set the active project name or path."""
        self._context.active_project = project
        logger.debug(f"Context project → {project}")
        self._save()

    def add_recent_file(self, path: str) -> None:
        """
        Add a file to the recent files list.

        Moves it to the front if already present.
        Trims the list to MAX_RECENT_FILES.
        """
        files = self._context.recent_files
        if path in files:
            files.remove(path)
        files.insert(0, path)
        self._context.recent_files = files[:MAX_RECENT_FILES]
        self._save()

    def add_tool_output(
        self,
        tool: str,
        action: str,
        output: str,
    ) -> None:
        """
        Store the result of a tool execution.

        Keeps the most recent MAX_TOOL_OUTPUTS entries.

        Args:
            tool:   Tool name.
            action: Action performed.
            output: Tool output string.
        """
        entry = {
            "tool":       tool,
            "action":     action,
            "output":     output[:500],   # Cap at 500 chars
            "timestamp":  datetime.utcnow().isoformat(),
        }
        self._context.tool_outputs.insert(0, entry)
        self._context.tool_outputs = self._context.tool_outputs[:MAX_TOOL_OUTPUTS]
        self._save()

    def get_last_tool_output(self, tool: str | None = None) -> str:
        """
        Return the most recent tool output.

        Args:
            tool: If specified, return the last output from that tool only.

        Returns:
            Output string, or empty string if not found.
        """
        outputs = self._context.tool_outputs
        if tool:
            outputs = [o for o in outputs if o.get("tool") == tool]
        return outputs[0]["output"] if outputs else ""

    def set_custom(self, key: str, value: Any) -> None:
        """Store a custom key-value pair in context."""
        self._context.custom[key] = value
        self._save()

    def get_custom(self, key: str, default: Any = None) -> Any:
        """Retrieve a custom value from context."""
        return self._context.custom.get(key, default)

    def clear_custom(self) -> None:
        """Clear all custom context values."""
        self._context.custom.clear()
        self._save()

    # ──────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable context summary."""
        ctx = self._context
        lines = [
            f"📁 CWD:      {ctx.cwd or 'Not set'}",
            f"🔌 Provider: {ctx.provider or 'Not set'} / {ctx.model or '?'}",
            f"📂 Project:  {ctx.active_project or 'None'}",
            f"📄 Recent:   {len(ctx.recent_files)} files",
            f"🔧 Outputs:  {len(ctx.tool_outputs)} stored",
            f"🔄 Session:  #{ctx.session_count}",
            f"🕐 Last:     {ctx.last_seen or 'Never'}",
        ]
        return "\n".join(lines)

    def to_prompt_fragment(self) -> str:
        """
        Format context for injection into LLM system prompt.

        Gives the LLM awareness of the current environment.
        """
        ctx = self._context
        parts = []
        if ctx.cwd:
            parts.append(f"Current directory: {ctx.cwd}")
        if ctx.active_project:
            parts.append(f"Active project: {ctx.active_project}")
        if ctx.recent_files:
            parts.append(f"Recent files: {', '.join(ctx.recent_files[:5])}")
        if ctx.tool_outputs:
            last = ctx.tool_outputs[0]
            parts.append(
                f"Last tool: {last['tool']}.{last['action']} → {last['output'][:100]}"
            )
        return "\n".join(parts) if parts else ""

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def _init_session(self) -> None:
        """Increment session counter and update last_seen timestamp."""
        self._context.session_count += 1
        self._context.last_seen      = datetime.utcnow().isoformat()

        # Set cwd to current directory if not already set
        if not self._context.cwd:
            self._context.cwd = str(Path.cwd())

        self._save()

    def _save(self) -> None:
        """Persist context to JSON file."""
        try:
            self._file.write_text(
                json.dumps(self._context.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as e:
            logger.warning(f"Could not save context: {e}")

    def _load(self) -> None:
        """Load context from JSON file if it exists."""
        if not self._file.exists():
            return
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            self._context = JarvisContext.from_dict(data)
            logger.info(f"Context loaded from {self._file}")
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.warning(f"Could not load context: {e}. Starting fresh.")
            self._context = JarvisContext()


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

context_manager = ContextManager()
