"""
tools/path_opener.py — Safe opener for the user's standard directories.

Only the well-known directories below can be opened, and every resolved
path is validated to stay inside the user's home directory before it is
handed to the desktop opener. Nothing from the user message is ever
interpolated into a shell command.

Supported directories:
    downloads, documents, desktop, pictures, music, videos, home
"""

import asyncio
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

# Directory alias → path relative to the user's home ("" means home itself)
USER_DIRECTORIES: dict[str, str] = {
    "downloads": "Downloads",
    "documents": "Documents",
    "desktop":   "Desktop",
    "pictures":  "Pictures",
    "music":     "Music",
    "videos":    "Videos",
    "home":      "",
}

# Desktop openers, tried in order
OPENER_COMMANDS = ("xdg-open", "gio", "nautilus", "nemo", "thunar", "dolphin")

# How many candidate files are listed back when a target is ambiguous
MAX_CANDIDATES = 10


@dataclass
class OpenResult:
    """
    Result of an open-path request.

    Attributes:
        success:        Whether something was actually opened.
        path:           The path that was opened.
        clarification:  Question to ask when the request is ambiguous.
        candidates:     Matching entries when the target is ambiguous.
        error:          Error message when the operation failed.
    """
    success:       bool
    path:          str        = ""
    clarification: str        = ""
    candidates:    list[str]  = field(default_factory=list)
    error:         str        = ""

    def to_string(self) -> str:
        """Format the result for injection into the LLM prompt."""
        if self.clarification:
            return self.clarification
        if not self.success:
            return f"❌ Could not open '{self.path}': {self.error}"
        return f"✅ Opened: {self.path}"


class PathOpener:
    """Opens known user directories (and files inside them) on the desktop."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = (home or Path.home()).resolve()

    async def open_directory(self, directory: str, target: str = "") -> OpenResult:
        """
        Open a known user directory, or a file inside it.

        Args:
            directory: One of the keys in USER_DIRECTORIES.
            target:    Optional words naming a file inside that directory.

        Returns:
            OpenResult describing what was opened, or a clarification
            question when the target matches zero or several files.
        """
        resolved = self.resolve_directory(directory)
        if not resolved:
            return OpenResult(
                success=False,
                path=directory,
                error=f"'{directory}' is not a known user directory.",
            )

        if not resolved.is_dir():
            return OpenResult(
                success=False,
                path=str(resolved),
                error="Directory does not exist on this system.",
            )

        path = resolved
        if target.strip():
            match = self._resolve_target(resolved, target)
            if match.clarification or not match.success:
                return match
            path = Path(match.path)

        return await self._open(path)

    def resolve_directory(self, directory: str) -> Path | None:
        """Resolve a directory alias to a validated path inside the home dir."""
        relative = USER_DIRECTORIES.get(directory.strip().lower())
        if relative is None:
            return None

        candidate = (self.home / relative).resolve()
        try:
            candidate.relative_to(self.home)
        except ValueError:
            logger.warning(f"Path escape attempt blocked: {directory!r}")
            return None
        return candidate

    def _resolve_target(self, directory: Path, target: str) -> OpenResult:
        """Find the single entry in `directory` matching the user's words."""
        words = [w for w in target.lower().split() if w]
        entries = sorted(p for p in directory.iterdir() if not p.name.startswith("."))
        matches = [
            p for p in entries
            if all(w in p.name.lower() for w in words)
        ]

        if not matches:
            listing = ", ".join(p.name for p in entries[:MAX_CANDIDATES])
            return OpenResult(
                success=False,
                path=str(directory),
                clarification=(
                    f"I could not find anything matching '{target}' in "
                    f"{directory.name or 'your home folder'}. "
                    + (f"It contains: {listing}. Which one did you mean?"
                       if listing else "The folder is empty.")
                ),
                candidates=[p.name for p in entries[:MAX_CANDIDATES]],
            )

        if len(matches) > 1:
            listing = ", ".join(p.name for p in matches[:MAX_CANDIDATES])
            return OpenResult(
                success=False,
                path=str(directory),
                clarification=(
                    f"There are several matches for '{target}' in "
                    f"{directory.name or 'your home folder'}: {listing}. "
                    f"Which one would you like me to open?"
                ),
                candidates=[p.name for p in matches[:MAX_CANDIDATES]],
            )

        return OpenResult(success=True, path=str(matches[0]))

    async def _open(self, path: Path) -> OpenResult:
        """Hand the validated path to the first available desktop opener."""
        opener = next((c for c in OPENER_COMMANDS if shutil.which(c)), None)
        if not opener:
            return OpenResult(
                success=False,
                path=str(path),
                error="No desktop opener (xdg-open) is available on this system.",
            )

        args = [opener, "open", str(path)] if opener == "gio" else [opener, str(path)]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except Exception as e:
            logger.error(f"PathOpener failed for {path}: {e}")
            return OpenResult(success=False, path=str(path), error=str(e))

        logger.info(f"PathOpener: {opener} {path} (pid={proc.pid})")
        return OpenResult(success=True, path=str(path))
