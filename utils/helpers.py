"""
utils/helpers.py — Shared utility functions for JARVIS.

Small, pure helper functions used across multiple modules.
No dependencies on other JARVIS modules (avoids circular imports).
"""

import os
import re
import sys
import platform
from datetime import datetime
from pathlib import Path


# ──────────────────────────────────────────────
# System info
# ──────────────────────────────────────────────

def get_system_info() -> dict:
    """
    Return basic system information.

    Returns:
        Dict with os, python version, architecture, hostname.
    """
    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "distro": platform.freedesktop_os_release().get("PRETTY_NAME", "Unknown")
                  if hasattr(platform, "freedesktop_os_release") else "Unknown",
        "python": sys.version.split()[0],
        "architecture": platform.machine(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
    }


def is_linux() -> bool:
    """Return True if running on Linux."""
    return platform.system().lower() == "linux"


# ──────────────────────────────────────────────
# Text utilities
# ──────────────────────────────────────────────

def truncate(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate a string to max_length characters.

    Args:
        text:       Input string.
        max_length: Maximum allowed length.
        suffix:     Appended when truncation occurs.

    Returns:
        Truncated string.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def clean_response(text: str) -> str:
    """
    Remove common LLM response artifacts.

    Strips leading/trailing whitespace and collapses
    excessive blank lines to a maximum of two.

    Args:
        text: Raw LLM response string.

    Returns:
        Cleaned string.
    """
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def word_count(text: str) -> int:
    """Return the number of words in a string."""
    return len(text.split())


def estimate_tokens(text: str) -> int:
    """
    Rough token count estimate (1 token ≈ 4 characters).

    Not accurate — use only for quick budget checks.

    Args:
        text: Input string.

    Returns:
        Estimated token count.
    """
    return max(1, len(text) // 4)


# ──────────────────────────────────────────────
# File utilities
# ──────────────────────────────────────────────

def ensure_dir(path: Path | str) -> Path:
    """
    Create a directory (and parents) if it doesn't exist.

    Args:
        path: Directory path.

    Returns:
        The resolved Path object.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_read(path: Path | str, encoding: str = "utf-8") -> str | None:
    """
    Read a file safely, returning None on error.

    Args:
        path:     File path.
        encoding: File encoding.

    Returns:
        File contents, or None if the file can't be read.
    """
    try:
        return Path(path).read_text(encoding=encoding)
    except (OSError, UnicodeDecodeError):
        return None


def safe_write(path: Path | str, content: str, encoding: str = "utf-8") -> bool:
    """
    Write content to a file safely.

    Args:
        path:     File path.
        content:  String to write.
        encoding: File encoding.

    Returns:
        True on success, False on failure.
    """
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding=encoding)
        return True
    except OSError:
        return False


# ──────────────────────────────────────────────
# Time utilities
# ──────────────────────────────────────────────

def now_str(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Return the current local datetime as a formatted string."""
    return datetime.now().strftime(fmt)


def utc_str(fmt: str = "%Y-%m-%dT%H:%M:%SZ") -> str:
    """Return the current UTC datetime as a formatted string."""
    return datetime.utcnow().strftime(fmt)


# ──────────────────────────────────────────────
# CLI utilities
# ──────────────────────────────────────────────

def confirm(prompt: str, default: bool = False) -> bool:
    """
    Ask the user a yes/no confirmation question.

    Args:
        prompt:  Question to display.
        default: Default answer if user just presses Enter.

    Returns:
        True for yes, False for no.
    """
    hint = "[Y/n]" if default else "[y/N]"
    try:
        answer = input(f"{prompt} {hint} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default

    if not answer:
        return default
    return answer in {"y", "yes"}
