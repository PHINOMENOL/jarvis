"""
tools/app_launcher.py — Desktop application launcher for JARVIS.

Launches Linux/Linux Mint applications by name using subprocess.
Detects whether an app is installed before attempting to launch.
Supports built-in apps and custom user-defined commands.

Compatible with: Ubuntu, Linux Mint, and most Debian-based distros.
"""

import asyncio
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Built-in app registry
# ──────────────────────────────────────────────

# Format: app_id → {cmd, aliases, description}
BUILTIN_APPS: dict[str, dict] = {
    "vscode": {
        "cmd": "code",
        "aliases": ["vs code", "vscode", "visual studio code", "code"],
        "description": "Visual Studio Code editor",
    },
    "chrome": {
        "cmd": "google-chrome",
        "aliases": ["chrome", "google chrome", "google-chrome"],
        "description": "Google Chrome browser",
    },
    "firefox": {
        "cmd": "firefox",
        "aliases": ["firefox", "mozilla", "mozilla firefox"],
        "description": "Firefox browser",
    },
    "terminal": {
        "cmd": "x-terminal-emulator",
        "aliases": ["terminal", "console", "bash", "shell", "xterm", "konsole"],
        "description": "Default terminal emulator",
    },
    "nautilus": {
        "cmd": "nautilus",
        "aliases": ["nautilus", "file manager", "files", "nemo"],
        "description": "File manager",
    },
    "calculator": {
        "cmd": "gnome-calculator",
        "aliases": ["calculator", "calc", "calculate", "gnome-calculator"],
        "description": "Calculator",
    },
    "libreoffice-writer": {
        "cmd": "libreoffice --writer",
        "aliases": ["libreoffice writer", "writer", "word processor"],
        "description": "LibreOffice Writer (word processor)",
    },
    "libreoffice-calc": {
        "cmd": "libreoffice --calc",
        "aliases": ["libreoffice calc", "libreoffice spreadsheet", "spreadsheet"],
        "description": "LibreOffice Calc (spreadsheet)",
    },
    "libreoffice-impress": {
        "cmd": "libreoffice --impress",
        "aliases": ["libreoffice impress", "impress", "presentation", "slides"],
        "description": "LibreOffice Impress (presentations)",
    },
    "gedit": {
        "cmd": "gedit",
        "aliases": ["gedit", "text editor", "notepad"],
        "description": "Text editor",
    },
    "vlc": {
        "cmd": "vlc",
        "aliases": ["vlc", "media player", "video player"],
        "description": "VLC media player",
    },
    "gimp": {
        "cmd": "gimp",
        "aliases": ["gimp", "image editor", "photo editor"],
        "description": "GIMP image editor",
    },
    "thunderbird": {
        "cmd": "thunderbird",
        "aliases": ["thunderbird", "email", "mail client"],
        "description": "Thunderbird email client",
    },
}

# Path to optional user-defined custom apps JSON
CUSTOM_APPS_FILE = Path.home() / ".jarvis_apps.json"


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class LaunchResult:
    """
    Result from an app launch attempt.

    Attributes:
        success:     Whether the app launched successfully.
        app_id:      The resolved app identifier.
        cmd:         The command that was executed.
        error:       Error message if launch failed.
        not_found:   True if the app is not installed.
    """
    success:   bool
    app_id:    str  = ""
    cmd:       str  = ""
    error:     str  = ""
    not_found: bool = False

    def to_string(self) -> str:
        """Format result for the LLM prompt."""
        if self.not_found:
            return (
                f"❌ Application '{self.app_id}' is not installed on this system.\n"
                f"You can install it with: sudo apt install {self.app_id}"
            )
        if not self.success:
            return f"❌ Failed to launch '{self.app_id}': {self.error}"
        return f"✅ Launched: {self.app_id} (`{self.cmd}`)"


# ──────────────────────────────────────────────
# App Launcher
# ──────────────────────────────────────────────

class AppLauncher:
    """
    Launches desktop applications on Linux/Linux Mint.

    Resolves app names (including aliases) to system commands,
    checks if the binary is installed, and launches detached
    processes that outlive the JARVIS session.
    """

    def __init__(self) -> None:
        self._apps: dict[str, dict] = dict(BUILTIN_APPS)
        self._load_custom_apps()
        logger.debug(f"AppLauncher ready | {len(self._apps)} apps registered")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def launch(self, app_name: str) -> LaunchResult:
        """
        Launch an application by name or alias.

        Args:
            app_name: App name, alias, or app_id (e.g. "vscode", "vs code").

        Returns:
            LaunchResult with success status and details.
        """
        app_name = app_name.strip().lower()
        logger.info(f"AppLauncher: launching '{app_name}'")

        # Resolve alias → app entry
        app_id, app_entry = self._resolve(app_name)
        if not app_entry:
            return LaunchResult(
                success=False,
                app_id=app_name,
                error=(
                    f"Unknown application '{app_name}'. "
                    f"Available: {', '.join(self._apps.keys())}"
                ),
            )

        cmd = app_entry["cmd"]
        binary = cmd.split()[0]  # First token is the executable

        # Check if binary is installed
        if not self._is_installed(binary):
            logger.warning(f"App not installed: {binary}")
            return LaunchResult(
                success=False,
                app_id=app_id,
                cmd=cmd,
                not_found=True,
            )

        # Launch detached (non-blocking, survives JARVIS exit)
        try:
            await self._launch_detached(cmd)
            logger.info(f"Launched: {app_id} ({cmd})")
            return LaunchResult(success=True, app_id=app_id, cmd=cmd)

        except Exception as e:
            logger.error(f"Launch failed [{app_id}]: {e}")
            return LaunchResult(success=False, app_id=app_id, cmd=cmd, error=str(e))

    def list_apps(self) -> list[dict]:
        """Return all registered apps with their descriptions."""
        return [
            {
                "id":          app_id,
                "cmd":         entry["cmd"],
                "description": entry.get("description", ""),
                "installed":   self._is_installed(entry["cmd"].split()[0]),
            }
            for app_id, entry in self._apps.items()
        ]

    def register(self, app_id: str, cmd: str, aliases: list[str] | None = None, description: str = "") -> None:
        """
        Register a custom application at runtime.

        Args:
            app_id:      Unique identifier.
            cmd:         Shell command to launch the app.
            aliases:     Alternative names for the app.
            description: Human-readable description.
        """
        self._apps[app_id] = {
            "cmd":         cmd,
            "aliases":     aliases or [app_id],
            "description": description,
        }
        logger.info(f"Custom app registered: {app_id} → {cmd}")

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _resolve(self, name: str) -> tuple[str, dict | None]:
        """
        Resolve an app name or alias to an (app_id, entry) pair.

        Checks direct app_id match first, then alias lists.
        """
        # Direct match
        if name in self._apps:
            return name, self._apps[name]

        # Alias match
        for app_id, entry in self._apps.items():
            if name in [a.lower() for a in entry.get("aliases", [])]:
                return app_id, entry

        return name, None

    def _is_installed(self, binary: str) -> bool:
        """Check if a binary exists on the system PATH."""
        return shutil.which(binary) is not None

    async def _launch_detached(self, cmd: str) -> None:
        """
        Launch a command as a detached background process.

        The process is started with stdout/stderr suppressed and
        will continue running after JARVIS exits.
        """
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,   # Detach from JARVIS process group
        )
        # Don't await proc — we want fire-and-forget
        logger.debug(f"Detached process started: pid={proc.pid} cmd={cmd!r}")

    def _load_custom_apps(self) -> None:
        """Load user-defined apps from ~/.jarvis_apps.json if it exists."""
        if not CUSTOM_APPS_FILE.exists():
            return
        try:
            import json
            data = json.loads(CUSTOM_APPS_FILE.read_text(encoding="utf-8"))
            for app_id, entry in data.items():
                self._apps[app_id] = entry
            logger.info(f"Loaded {len(data)} custom apps from {CUSTOM_APPS_FILE}")
        except Exception as e:
            logger.warning(f"Could not load custom apps file: {e}")
