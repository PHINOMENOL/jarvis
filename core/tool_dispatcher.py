"""
core/tool_dispatcher.py — Tool dispatcher for JARVIS.

Receives a ClassificationResult from the IntentClassifier and
routes it to the correct tool. Returns a structured DispatchResult
that the Assistant uses to build the final LLM prompt.

Flow:
    IntentClassifier → ToolDispatcher → Tool → DispatchResult → LLM
"""

from dataclasses import dataclass
from core.intent_classifier import ClassificationResult, Intent
from core.logger import get_logger

logger = get_logger(__name__)

# Minimum confidence required to dispatch a tool
CONFIDENCE_THRESHOLD = 0.6


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class DispatchResult:
    """
    Result returned after tool execution.

    Attributes:
        success:       Whether the tool ran without errors.
        intent:        The intent that was dispatched.
        tool_output:   Raw output from the tool.
        error:         Error message if success is False.
        skipped:       True if no tool was dispatched (chat/unknown).
        clarification: Question to put to the user instead of answering.
    """
    success:       bool
    intent:        Intent
    tool_output:   str  = ""
    error:         str  = ""
    skipped:       bool = False
    clarification: str  = ""

    def to_prompt_fragment(self) -> str | None:
        """
        Format the tool result for injection into the LLM prompt.

        Returns None if the tool was skipped or failed silently.
        """
        if self.skipped:
            return None
        if self.clarification:
            return None
        if not self.success:
            return f"[Tool Error]\n{self.error}\n[/Tool Error]"
        return f"[Tool Result]\n{self.tool_output}\n[/Tool Result]"


# ──────────────────────────────────────────────
# Dispatcher
# ──────────────────────────────────────────────

class ToolDispatcher:
    """
    Routes classified intents to their tool implementations.

    Each intent maps to a handler method. Handlers import their
    tool lazily to keep startup fast and dependencies optional.
    """

    async def dispatch(self, result: ClassificationResult) -> DispatchResult:
        """
        Dispatch a classified intent to the appropriate tool.

        Args:
            result: Output from IntentClassifier.classify().

        Returns:
            DispatchResult with tool output or error info.
        """
        intent = result.intent
        params = result.params
        confidence = result.confidence

        logger.info(
            f"Dispatching | intent={intent.value} "
            f"confidence={confidence:.2f} params={params}"
        )

        # Skip tool dispatch for chat and unknown intents
        if intent in {Intent.CHAT, Intent.UNKNOWN}:
            return DispatchResult(
                success=True,
                intent=intent,
                skipped=True,
            )

        # An incomplete request is answered with a question, never a guess
        if intent == Intent.CLARIFY:
            return DispatchResult(
                success=True,
                intent=intent,
                clarification=params.get("question", "Could you rephrase that?"),
            )

        # Skip if confidence is too low
        if confidence < CONFIDENCE_THRESHOLD:
            logger.info(
                f"Confidence {confidence:.2f} below threshold "
                f"{CONFIDENCE_THRESHOLD} — falling back to chat."
            )
            return DispatchResult(
                success=True,
                intent=intent,
                skipped=True,
            )

        # Route to the correct handler
        handlers = {
            Intent.SYSTEM_STATUS:  self._handle_system_status,
            Intent.OPEN_PATH:      self._handle_open_path,
            Intent.TERMINAL:       self._handle_terminal,
            Intent.FILESYSTEM:     self._handle_filesystem,
            Intent.LAUNCH_APP:     self._handle_launch_app,
            Intent.WRITE_DOCUMENT: self._handle_write_document,
        }

        handler = handlers.get(intent)
        if not handler:
            return DispatchResult(
                success=False,
                intent=intent,
                error=f"No handler registered for intent '{intent.value}'.",
            )

        try:
            return await handler(params)
        except Exception as e:
            logger.error(f"Tool handler error [{intent.value}]: {e}")
            return DispatchResult(
                success=False,
                intent=intent,
                error=f"Tool execution failed: {e}",
            )

    # ──────────────────────────────────────────
    # Handlers
    # ──────────────────────────────────────────

    async def _handle_system_status(self, params: dict) -> DispatchResult:
        """Collect real machine metrics via the system monitor tool."""
        from tools.system_monitor import SystemMonitor, format_system_status

        operation = params.get("operation", "full").strip() or "full"

        monitor = SystemMonitor()
        status = await monitor.get_status()

        if not status.success:
            return DispatchResult(
                success=False,
                intent=Intent.SYSTEM_STATUS,
                error=(
                    f"System status could not be collected: {status.error}"
                ),
            )

        return DispatchResult(
            success=True,
            intent=Intent.SYSTEM_STATUS,
            tool_output=format_system_status(status, operation),
        )

    async def _handle_open_path(self, params: dict) -> DispatchResult:
        """Open one of the user's standard directories."""
        from tools.path_opener import PathOpener

        directory = params.get("directory", "").strip()
        target    = params.get("target", "").strip()

        if not directory:
            return DispatchResult(
                success=True,
                intent=Intent.OPEN_PATH,
                clarification="Which folder would you like me to open?",
            )

        opener = PathOpener()
        result = await opener.open_directory(directory, target)

        if result.clarification:
            return DispatchResult(
                success=True,
                intent=Intent.OPEN_PATH,
                clarification=result.clarification,
            )

        if not result.success:
            return DispatchResult(
                success=False,
                intent=Intent.OPEN_PATH,
                error=result.to_string(),
            )

        return DispatchResult(
            success=True,
            intent=Intent.OPEN_PATH,
            tool_output=result.to_string(),
        )

    async def _handle_terminal(self, params: dict) -> DispatchResult:
        """Execute a shell command via the terminal tool."""
        from tools.terminal import TerminalExecutor

        command = params.get("command", "").strip()
        if not command:
            return DispatchResult(
                success=True,
                intent=Intent.TERMINAL,
                clarification="What command would you like me to run?",
            )

        executor = TerminalExecutor()
        result = await executor.execute(command)
        return DispatchResult(
            success=True,
            intent=Intent.TERMINAL,
            tool_output=result.to_string(),
        )

    async def _handle_filesystem(self, params: dict) -> DispatchResult:
        """Perform a filesystem operation via the file manager tool."""
        from tools.file_manager import FileManager

        operation = params.get("operation", "").strip()
        path      = params.get("path", "").strip()
        content   = params.get("content", "").strip()

        if not operation:
            return DispatchResult(
                success=True,
                intent=Intent.FILESYSTEM,
                clarification="Which file operation would you like me to perform?",
            )

        fm = FileManager()
        result = await fm.execute(operation=operation, path=path, content=content)
        return DispatchResult(
            success=result.success,
            intent=Intent.FILESYSTEM,
            tool_output=result.to_string() if result.success else "",
            error=result.to_string() if not result.success else "",
        )

    async def _handle_launch_app(self, params: dict) -> DispatchResult:
        """Launch a desktop application via the app launcher tool."""
        from tools.app_launcher import AppLauncher

        app = params.get("app", "").strip()
        if not app:
            return DispatchResult(
                success=True,
                intent=Intent.LAUNCH_APP,
                clarification="What would you like me to open?",
            )

        launcher = AppLauncher()
        result = await launcher.launch(app)
        return DispatchResult(
            success=result.success,
            intent=Intent.LAUNCH_APP,
            tool_output=result.to_string() if result.success else "",
            error=result.to_string() if not result.success else "",
        )

    async def _handle_write_document(self, params: dict) -> DispatchResult:
        """Create or edit a document via the document writer tool."""
        from tools.document_writer import DocumentWriter

        fmt      = params.get("format", "txt")
        filename = params.get("filename", "")
        content  = params.get("content", "")

        writer = DocumentWriter()
        result = await writer.create(
            content=content,
            filename=filename,
            fmt=fmt,
        )
        return DispatchResult(
            success=result.success,
            intent=Intent.WRITE_DOCUMENT,
            tool_output=result.to_string() if result.success else "",
            error=result.to_string() if not result.success else "",
        )


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

dispatcher = ToolDispatcher()
