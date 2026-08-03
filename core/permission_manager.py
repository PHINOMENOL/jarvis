"""
core/permission_manager.py — Permission manager for JARVIS.

Guards sensitive operations behind user confirmation.
Every destructive or risky action must pass through here
before execution.

Sensitive operations:
  - File deletion
  - File/directory moves
  - Shell command execution
  - Network access
  - Browser automation (Phase 5)

Design:
  - CLI prompt by default
  - GUI dialog hook ready for Phase 5
  - Allow/deny/always-allow per action
  - Session-level permission cache
  - Full audit log
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Awaitable

from rich.console import Console
from rich.panel import Panel

from core.logger import get_logger
from core.events import bus, Events

logger  = get_logger(__name__)
console = Console()


# ──────────────────────────────────────────────
# Permission decision
# ──────────────────────────────────────────────

class Decision(str, Enum):
    ALLOW        = "allow"        # Allow once
    DENY         = "deny"         # Deny once
    ALWAYS_ALLOW = "always_allow" # Allow for rest of session
    ALWAYS_DENY  = "always_deny"  # Deny for rest of session


# ──────────────────────────────────────────────
# Audit entry
# ──────────────────────────────────────────────

@dataclass
class AuditEntry:
    """
    A single permission decision record.

    Attributes:
        action:    The action that was requested.
        details:   Additional context about the action.
        decision:  The decision that was made.
        timestamp: When the decision was made.
        source:    What component requested permission.
    """
    action:    str
    details:   str
    decision:  Decision
    timestamp: str  = ""
    source:    str  = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.utcnow().isoformat()

    def to_string(self) -> str:
        icon = "✅" if self.decision in {Decision.ALLOW, Decision.ALWAYS_ALLOW} else "❌"
        return f"{icon} [{self.timestamp[:19]}] {self.action} — {self.decision.value}"


# ──────────────────────────────────────────────
# Risk levels
# ──────────────────────────────────────────────

# Maps action patterns to risk level descriptions
RISK_MAP: dict[str, tuple[str, str]] = {
    "file_manager.delete": ("🔴 HIGH",   "Permanently deletes a file. Cannot be undone."),
    "file_manager.move":   ("🟡 MEDIUM", "Moves a file to a new location."),
    "file_manager.write":  ("🟢 LOW",    "Writes content to a file."),
    "terminal.run":        ("🔴 HIGH",   "Executes a shell command on your system."),
    "web_search.search":   ("🟢 LOW",    "Performs a web search."),
    "app_launcher.open":   ("🟢 LOW",    "Launches a desktop application."),
}

DEFAULT_RISK = ("🟡 MEDIUM", "Performs a potentially sensitive operation.")


# ──────────────────────────────────────────────
# Permission Manager
# ──────────────────────────────────────────────

class PermissionManager:
    """
    Guards sensitive JARVIS operations behind user confirmation.

    Maintains a session cache of always-allow / always-deny
    decisions so the user isn't asked repeatedly for the same
    operation type.

    Phase 5: Replace `_prompt_cli()` with a GUI dialog hook.
    """

    def __init__(self) -> None:
        # Session cache: action → Decision (ALWAYS_ALLOW or ALWAYS_DENY)
        self._cache:     dict[str, Decision] = {}
        self._audit_log: list[AuditEntry]   = []

        # Optional GUI hook — set this to replace CLI prompt
        # Signature: async (action: str, details: str, risk: str) -> Decision
        self.gui_hook: Callable | None = None

        logger.info("PermissionManager ready")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def request(
        self,
        action:  str,
        details: str = "",
        source:  str = "",
    ) -> bool:
        """
        Request permission to perform a sensitive action.

        Checks the session cache first. If no cached decision,
        prompts the user (CLI or GUI).

        Args:
            action:  Dot-notation action key (e.g. "terminal.run").
            details: Human-readable description of what will happen.
            source:  The component requesting permission.

        Returns:
            True if allowed, False if denied.
        """
        logger.info(f"Permission requested: {action!r} | {details!r} | source={source}")

        # Check session cache
        cached = self._cache.get(action)
        if cached == Decision.ALWAYS_ALLOW:
            self._record(action, details, Decision.ALWAYS_ALLOW, source)
            return True
        if cached == Decision.ALWAYS_DENY:
            self._record(action, details, Decision.ALWAYS_DENY, source)
            logger.info(f"Permission auto-denied (cached): {action}")
            return False

        # Prompt user
        decision = await self._prompt(action, details)

        # Update cache for session-level decisions
        if decision in {Decision.ALWAYS_ALLOW, Decision.ALWAYS_DENY}:
            self._cache[action] = decision

        self._record(action, details, decision, source)

        allowed = decision in {Decision.ALLOW, Decision.ALWAYS_ALLOW}
        logger.info(f"Permission {'granted' if allowed else 'denied'}: {action}")

        # Emit event
        await bus.emit(
            Events.TOOL_EXECUTED if allowed else Events.ERROR_OCCURRED,
            {"action": action, "allowed": allowed},
            source="permission_manager",
        )

        return allowed

    def is_auto_allowed(self, action: str) -> bool:
        """Return True if action has a cached ALWAYS_ALLOW decision."""
        return self._cache.get(action) == Decision.ALWAYS_ALLOW

    def reset_cache(self, action: str | None = None) -> None:
        """
        Clear cached permission decisions.

        Args:
            action: Clear only this action. If None, clear all.
        """
        if action:
            self._cache.pop(action, None)
            logger.info(f"Permission cache cleared: {action}")
        else:
            self._cache.clear()
            logger.info("Permission cache cleared (all)")

    def audit_log(self, limit: int = 20) -> list[AuditEntry]:
        """Return the most recent permission decisions."""
        return self._audit_log[-limit:]

    def audit_summary(self) -> str:
        """Return a formatted audit log string."""
        if not self._audit_log:
            return "No permission requests recorded."
        return "\n".join(e.to_string() for e in self._audit_log[-20:])

    # ──────────────────────────────────────────
    # Prompt
    # ──────────────────────────────────────────

    async def _prompt(self, action: str, details: str) -> Decision:
        """
        Prompt the user for a permission decision.

        Uses GUI hook if set, otherwise falls back to CLI prompt.
        """
        if self.gui_hook:
            try:
                risk_label, _ = RISK_MAP.get(action, DEFAULT_RISK)
                return await self.gui_hook(action, details, risk_label)
            except Exception as e:
                logger.warning(f"GUI hook failed, falling back to CLI: {e}")

        return await self._prompt_cli(action, details)

    async def _prompt_cli(self, action: str, details: str) -> Decision:
        """
        Show a rich CLI permission prompt.

        Runs the blocking input() in an executor to stay async.
        """
        risk_label, risk_desc = RISK_MAP.get(action, DEFAULT_RISK)

        console.print(Panel(
            f"[bold yellow]⚠️  Permission Required[/bold yellow]\n\n"
            f"[bold]Action:[/bold]  {action}\n"
            f"[bold]Details:[/bold] {details or 'No additional details'}\n"
            f"[bold]Risk:[/bold]    {risk_label} — {risk_desc}",
            border_style="yellow",
            title="JARVIS Security",
        ))
        console.print(
            "  [bold][y][/bold] Allow once  "
            "[bold][n][/bold] Deny  "
            "[bold][a][/bold] Always allow  "
            "[bold][d][/bold] Always deny\n"
        )

        loop = asyncio.get_event_loop()
        try:
            answer = await loop.run_in_executor(
                None, lambda: input("Decision [y/n/a/d]: ").strip().lower()
            )
        except (EOFError, KeyboardInterrupt):
            return Decision.DENY

        mapping = {
            "y": Decision.ALLOW,
            "yes": Decision.ALLOW,
            "n": Decision.DENY,
            "no": Decision.DENY,
            "a": Decision.ALWAYS_ALLOW,
            "always": Decision.ALWAYS_ALLOW,
            "d": Decision.ALWAYS_DENY,
        }
        return mapping.get(answer, Decision.DENY)

    # ──────────────────────────────────────────
    # Audit
    # ──────────────────────────────────────────

    def _record(
        self,
        action:   str,
        details:  str,
        decision: Decision,
        source:   str,
    ) -> None:
        """Append a decision to the audit log."""
        entry = AuditEntry(
            action=action,
            details=details,
            decision=decision,
            source=source,
        )
        self._audit_log.append(entry)
        logger.debug(f"Audit: {entry.to_string()}")


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

permission_manager = PermissionManager()
