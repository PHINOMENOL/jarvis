"""
core/tools.py — Tool registry for JARVIS.

Provides a central registry that maps tool names to their
implementations. The Assistant uses this to discover and execute
tools based on user intent.

Phase 1: Registry scaffolding only. All tools are registered but
         return placeholder responses.
Phase 2: Plug in real implementations from the tools/ package and
         add an intent classifier to auto-select tools.

Tool contract:
  Every tool must be an async callable with the signature:
      async def execute(input: str) -> str

  It receives a string (the user message or extracted parameters)
  and returns a string result that gets injected into the LLM prompt.
"""

from dataclasses import dataclass, field
from typing import Callable, Awaitable

from core.logger import get_logger

logger = get_logger(__name__)

# Type alias for a tool callable
ToolFn = Callable[[str], Awaitable[str]]


# ──────────────────────────────────────────────
# Tool descriptor
# ──────────────────────────────────────────────

@dataclass
class Tool:
    """
    Metadata and callable for a single JARVIS tool.

    Attributes:
        name:        Unique identifier used to look up the tool.
        description: Human-readable description (used by intent classifier).
        execute:     Async function that runs the tool.
        enabled:     Whether the tool is available for dispatch.
    """
    name: str
    description: str
    execute: ToolFn
    enabled: bool = True


# ──────────────────────────────────────────────
# Placeholder tool implementations
# ──────────────────────────────────────────────

async def _placeholder(tool_name: str, input: str) -> str:
    """Generic placeholder returned by unimplemented tools."""
    return f"[Tool '{tool_name}' is registered but not yet implemented.]"


async def _file_manager(input: str) -> str:
    # TODO (Phase 2): Implement using tools/file_manager.py
    return await _placeholder("file_manager", input)


async def _terminal(input: str) -> str:
    # TODO (Phase 2): Implement using tools/terminal.py
    # SECURITY NOTE: Requires sandboxing / user confirmation before exec.
    return await _placeholder("terminal", input)


async def _app_launcher(input: str) -> str:
    # TODO (Phase 2): Implement using tools/app_launcher.py
    return await _placeholder("app_launcher", input)


async def _document_writer(input: str) -> str:
    # TODO (Phase 2): Implement using tools/document_writer.py
    return await _placeholder("document_writer", input)


async def _system_monitor(input: str) -> str:
    """Return real machine metrics. `input` selects full/cpu/memory/disk."""
    from tools.system_monitor import SystemMonitor, format_system_status

    status = await SystemMonitor().get_status()
    if not status.success:
        return f"System status could not be collected: {status.error}"
    return format_system_status(status, input.strip() or "full")


# ──────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────

class ToolRegistry:
    """
    Central registry for all JARVIS tools.

    Tools are registered at startup and can be looked up by name.
    The Assistant calls `dispatch()` to run a named tool, and
    `list_tools()` to expose available tools to the LLM or UI.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._register_defaults()
        logger.info(
            f"ToolRegistry initialised with {len(self._tools)} tools: "
            f"{list(self._tools.keys())}"
        )

    def register(self, tool: Tool) -> None:
        """
        Register a tool in the registry.

        Overwrites any existing tool with the same name.

        Args:
            tool: A Tool instance to register.
        """
        self._tools[tool.name] = tool
        logger.debug(f"Tool registered: '{tool.name}'")

    async def dispatch(self, tool_name: str, input: str) -> str:
        """
        Execute a registered tool by name.

        Args:
            tool_name: The name of the tool to run.
            input:     Input string passed to the tool.

        Returns:
            The tool's string output.

        Raises:
            KeyError:    If the tool name is not registered.
            RuntimeError: If the tool is disabled.
        """
        if tool_name not in self._tools:
            raise KeyError(f"Tool '{tool_name}' is not registered.")

        tool = self._tools[tool_name]

        if not tool.enabled:
            raise RuntimeError(f"Tool '{tool_name}' is currently disabled.")

        logger.info(f"Dispatching tool: '{tool_name}' | input={input!r:.60}")

        result = await tool.execute(input)
        logger.debug(f"Tool '{tool_name}' result: {result!r:.120}")
        return result

    def list_tools(self, enabled_only: bool = True) -> list[dict]:
        """
        Return a list of tool descriptors.

        Args:
            enabled_only: If True, only return enabled tools.

        Returns:
            List of {"name": ..., "description": ..., "enabled": ...} dicts.
        """
        tools = self._tools.values()
        if enabled_only:
            tools = (t for t in tools if t.enabled)  # type: ignore[assignment]
        return [
            {"name": t.name, "description": t.description, "enabled": t.enabled}
            for t in tools
        ]

    def enable(self, tool_name: str) -> None:
        """Enable a registered tool."""
        self._tools[tool_name].enabled = True
        logger.info(f"Tool enabled: '{tool_name}'")

    def disable(self, tool_name: str) -> None:
        """Disable a registered tool without removing it."""
        self._tools[tool_name].enabled = False
        logger.info(f"Tool disabled: '{tool_name}'")

    # ──────────────────────────────────────────
    # Default tools
    # ──────────────────────────────────────────

    def _register_defaults(self) -> None:
        """Register all built-in Phase 1 placeholder tools."""
        defaults = [
            Tool(
                name="file_manager",
                description=(
                    "Read, write, move, delete, or list files and directories "
                    "on the local filesystem."
                ),
                execute=_file_manager,
                enabled=False,  # Enable in Phase 2
            ),
            Tool(
                name="terminal",
                description=(
                    "Execute shell commands on the Linux terminal and return "
                    "their output."
                ),
                execute=_terminal,
                enabled=False,  # Enable in Phase 2 (requires sandboxing)
            ),
            Tool(
                name="app_launcher",
                description=(
                    "Launch desktop applications (e.g. browser, VS Code, "
                    "file manager) on Linux."
                ),
                execute=_app_launcher,
                enabled=False,  # Enable in Phase 2
            ),
            Tool(
                name="system_monitor",
                description=(
                    "Report real CPU, RAM, disk, OS, hostname and uptime "
                    "information measured on this machine."
                ),
                execute=_system_monitor,
            ),
            Tool(
                name="document_writer",
                description=(
                    "Create or edit text documents, reports, and notes, "
                    "and save them to disk."
                ),
                execute=_document_writer,
                enabled=False,  # Enable in Phase 2
            ),
        ]
        for tool in defaults:
            self.register(tool)
