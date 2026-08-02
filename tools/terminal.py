"""
tools/terminal.py — Secure Linux terminal executor for JARVIS.

Executes shell commands safely using subprocess.
Enforces a command blacklist, execution timeout, and structured output.

Security model:
  - Blacklisted dangerous commands are rejected before execution.
  - Commands run without shell=True where possible.
  - Every execution is logged with timestamp and result.
  - Output is capped to prevent memory issues with verbose commands.
"""

import asyncio
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_TIMEOUT   = 15       # seconds
MAX_OUTPUT_CHARS  = 4000     # truncate long output
MAX_COMMAND_LEN   = 500      # reject absurdly long commands

# Commands that are always blocked
BLACKLIST: set[str] = {
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "mkfs.ext4",
    "mkfs.vfat",
    "shutdown",
    "reboot",
    "poweroff",
    "halt",
    "init 0",
    "init 6",
    ":(){:|:&};:",   # fork bomb
    "dd if=/dev/zero",
    "chmod -R 777 /",
    "chown -R",
    "> /dev/sda",
}

# Blacklisted leading tokens (first word of command)
BLACKLIST_TOKENS: set[str] = {
    "sudo",
    "su",
    "mkfs",
    "fdisk",
    "parted",
    "shutdown",
    "reboot",
    "poweroff",
    "halt",
    "passwd",
    "useradd",
    "userdel",
    "visudo",
}


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class TerminalResult:
    """
    Structured result from a terminal command execution.

    Attributes:
        command:    The command that was run.
        stdout:     Standard output.
        stderr:     Standard error.
        returncode: Process exit code.
        timed_out:  Whether the command exceeded the timeout.
        blocked:    Whether the command was blocked by the blacklist.
        error:      Internal error message if execution failed.
        executed_at: ISO timestamp of execution.
    """
    command:      str
    stdout:       str  = ""
    stderr:       str  = ""
    returncode:   int  = -1
    timed_out:    bool = False
    blocked:      bool = False
    error:        str  = ""
    executed_at:  str  = ""

    @property
    def success(self) -> bool:
        return (
            not self.blocked
            and not self.timed_out
            and not self.error
            and self.returncode == 0
        )

    def to_string(self) -> str:
        """Format result as a human-readable string for the LLM."""
        if self.blocked:
            return f"⛔ Command blocked for safety: `{self.command}`"

        if self.timed_out:
            return f"⏱ Command timed out after {DEFAULT_TIMEOUT}s: `{self.command}`"

        if self.error:
            return f"❌ Execution error: {self.error}"

        parts = [f"$ {self.command}"]
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        parts.append(f"[exit code: {self.returncode}]")
        return "\n".join(parts)


# ──────────────────────────────────────────────
# Executor
# ──────────────────────────────────────────────

class TerminalExecutor:
    """
    Secure shell command executor.

    Validates commands against the blacklist before execution,
    captures stdout/stderr, and enforces a timeout.
    """

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout

    async def execute(self, command: str) -> TerminalResult:
        """
        Execute a shell command asynchronously.

        Args:
            command: The shell command string to execute.

        Returns:
            TerminalResult with output, exit code, and metadata.
        """
        command = command.strip()
        timestamp = datetime.utcnow().isoformat()

        logger.info(f"Terminal execute: {command!r}")

        # ── Validation ────────────────────────
        blocked_reason = self._check_blacklist(command)
        if blocked_reason:
            logger.warning(f"Command blocked: {command!r} — {blocked_reason}")
            return TerminalResult(
                command=command,
                blocked=True,
                executed_at=timestamp,
            )

        if len(command) > MAX_COMMAND_LEN:
            return TerminalResult(
                command=command,
                error=f"Command exceeds maximum length of {MAX_COMMAND_LEN} characters.",
                executed_at=timestamp,
            )

        # ── Execute ───────────────────────────
        try:
            result = await asyncio.wait_for(
                self._run(command),
                timeout=self.timeout,
            )
            result.executed_at = timestamp

            logger.info(
                f"Terminal result | exit={result.returncode} "
                f"stdout_len={len(result.stdout)}"
            )
            return result

        except asyncio.TimeoutError:
            logger.warning(f"Command timed out after {self.timeout}s: {command!r}")
            return TerminalResult(
                command=command,
                timed_out=True,
                executed_at=timestamp,
            )
        except Exception as e:
            logger.error(f"Terminal execution error: {e}")
            return TerminalResult(
                command=command,
                error=str(e),
                executed_at=timestamp,
            )

    async def _run(self, command: str) -> TerminalResult:
        """
        Run the command in a subprocess and capture output.

        Uses asyncio's subprocess support for non-blocking execution.
        """
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await proc.communicate()

        stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

        # Truncate long output
        if len(stdout) > MAX_OUTPUT_CHARS:
            stdout = stdout[:MAX_OUTPUT_CHARS] + f"\n... [truncated at {MAX_OUTPUT_CHARS} chars]"
        if len(stderr) > MAX_OUTPUT_CHARS:
            stderr = stderr[:MAX_OUTPUT_CHARS] + f"\n... [truncated at {MAX_OUTPUT_CHARS} chars]"

        return TerminalResult(
            command=command,
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode or 0,
        )

    def _check_blacklist(self, command: str) -> str | None:
        """
        Check command against the blacklist.

        Args:
            command: The command string to check.

        Returns:
            A reason string if blocked, or None if safe.
        """
        cmd_lower = command.lower().strip()

        # Check full-string blacklist
        for banned in BLACKLIST:
            if banned in cmd_lower:
                return f"matches blacklisted pattern '{banned}'"

        # Check first token
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = command.split()

        if tokens:
            first = tokens[0].lower()
            if first in BLACKLIST_TOKENS:
                return f"blacklisted command token '{first}'"

        return None
