"""
plugins/system_info.py — Built-in system info plugin for JARVIS.

Demonstrates the plugin system with a simple system info action.
This plugin is auto-loaded at startup.

Trigger phrases:
  - "system info"
  - "how is my computer"
  - "check system"
"""

from plugins.base import BasePlugin, PluginAction
from core.logger import get_logger

logger = get_logger(__name__)


class SystemInfoPlugin(BasePlugin):
    """
    Plugin that provides quick system status.
    Uses the SystemMonitor tool internally.
    """

    name        = "system_info"
    description = "Quick system status — CPU, RAM, disk, battery"
    version     = "1.0.0"
    author      = "JARVIS Core"

    def register(self) -> list[PluginAction]:
        return [
            PluginAction(
                name="system_status",
                description="Get current CPU, RAM, disk, and battery status",
                handler=self._get_status,
                intents=["system info", "how is my computer", "check system",
                         "cpu usage", "ram usage", "disk space", "battery"],
            ),
            PluginAction(
                name="top_processes",
                description="Show top CPU-consuming processes",
                handler=self._get_processes,
                intents=["top processes", "top process", "what is running", "heavy processes", "processes"],
            ),
        ]

    async def on_startup(self) -> None:
        logger.info("SystemInfoPlugin ready")

    async def _get_status(self, params: dict) -> str:
        """Return full system status."""
        from tools.system_monitor import SystemMonitor
        monitor = SystemMonitor()
        result  = await monitor.get_status()
        return result.to_string()

    async def _get_processes(self, params: dict) -> str:
        """Return top processes by CPU usage."""
        from tools.system_monitor import SystemMonitor
        monitor   = SystemMonitor()
        processes = await monitor.get_processes(limit=10)
        if not processes:
            return "No process data available."
        lines = ["📊 Top Processes by CPU:"]
        for i, p in enumerate(processes, 1):
            lines.append(
                f"  {i:2}. {p['name']:<22} CPU: {p['cpu']:.1f}%  "
                f"RAM: {p['ram']:.1f}%"
            )
        return "\n".join(lines)


class WebSearchPlugin(BasePlugin):
    """
    Plugin that exposes web search as a JARVIS action.
    """

    name        = "web_search"
    description = "Search the web using DuckDuckGo"
    version     = "1.0.0"
    author      = "JARVIS Core"

    def register(self) -> list[PluginAction]:
        return [
            PluginAction(
                name="search",
                description="Search the web for information",
                handler=self._search,
                intents=["search", "google", "look up", "find online",
                         "web search", "search for"],
            ),
        ]

    async def on_startup(self) -> None:
        logger.info("WebSearchPlugin ready")

    async def _search(self, params: dict) -> str:
        """Perform a web search."""
        from tools.web_search import WebSearch
        query = params.get("query", "").strip()
        if not query:
            return "Please provide a search query."
        ws     = WebSearch()
        result = await ws.search(query, max_results=5)
        return result.to_string()
