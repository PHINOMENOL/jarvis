"""
core/logger.py — Centralised logging for JARVIS.

Built on loguru for zero-boilerplate, structured, colourised logging.
All modules obtain a logger via `get_logger(__name__)`.
`setup_logging()` is called once at startup from app.py.

Usage:
    from core.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Hello from module X")
    logger.debug("Detailed debug info: {data}", data=payload)
"""

import sys
from pathlib import Path

from loguru import logger as _loguru_logger
from typing import Any

# Type alias for annotating logger instances passed around


# ──────────────────────────────────────────────
# Internal state
# ──────────────────────────────────────────────

_is_configured = False   # Guard against double-initialisation


# ──────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────

def setup_logging(
    log_level: str | None = None,
    log_file: Path | None = None,
    rotation: str | None = None,
    retention: str | None = None,
) -> None:
    """
    Configure loguru sinks (stdout + rotating file).

    Should be called exactly once at application startup.
    Subsequent calls are no-ops unless _is_configured is reset.

    Args:
        log_level:  Override the log level (default: from settings).
        log_file:   Override the log file path (default: from settings).
        rotation:   Log rotation rule e.g. "10 MB" or "midnight".
        retention:  Log retention rule e.g. "7 days".
    """
    global _is_configured

    if _is_configured:
        return

    # Import here to avoid circular imports during early startup
    from config import settings

    level = log_level or settings.log_level.value
    file_path = log_file or settings.log_file
    rot = rotation or settings.log_rotation
    ret = retention or settings.log_retention

    # Remove loguru's default stderr sink
    _loguru_logger.remove()

    # ── Stdout sink (colourised, human-readable) ───────────
    _loguru_logger.add(
        sys.stdout,
        level=level,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=True,
        diagnose=False,   # Set True for deeper tracebacks in dev
    )

    # ── File sink (plain text, rotated) ───────────────────
    _loguru_logger.add(
        str(file_path),
        level=level,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{line} — {message}"
        ),
        rotation=rot,
        retention=ret,
        compression="gz",   # Compress rotated files
        encoding="utf-8",
        backtrace=True,
        diagnose=False,
        enqueue=True,       # Non-blocking writes (thread-safe)
    )

    _is_configured = True
    _loguru_logger.info(
        f"Logging initialised | level={level} | file={file_path}"
    )


# ──────────────────────────────────────────────
# Public interface
# ──────────────────────────────────────────────

def get_logger(name: str) -> Any:
    """
    Return a loguru logger bound to the given module name.

    All log records emitted through this logger will carry
    the `name` in their output, making it easy to filter logs
    by module.

    Args:
        name: Typically passed as `__name__` from the calling module.

    Returns:
        A loguru Logger instance.
    """
    return _loguru_logger.bind(name=name)


def reset_logging() -> None:
    """
    Reset logging configuration (useful in tests).

    Removes all sinks and clears the configured flag so
    `setup_logging()` can be called again.
    """
    global _is_configured
    _loguru_logger.remove()
    _is_configured = False
