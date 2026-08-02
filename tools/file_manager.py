"""
tools/file_manager.py — Safe filesystem operations for JARVIS.

All operations are sandboxed to an allowed workspace directory.
Attempts to access paths outside the workspace are rejected.

Supported operations:
    read, write, append, delete, rename, move, copy,
    list, search, mkdir
"""

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_WORKSPACE = Path.home() / "jarvis_workspace"
MAX_READ_BYTES    = 50_000   # 50KB read limit


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class FileResult:
    """
    Structured result from a file manager operation.

    Attributes:
        success:    Whether the operation succeeded.
        operation:  The operation that was performed.
        path:       The target path.
        output:     Human-readable result or file contents.
        error:      Error message if success is False.
    """
    success:   bool
    operation: str
    path:      str  = ""
    output:    str  = ""
    error:     str  = ""

    def to_string(self) -> str:
        """Format result for injection into the LLM prompt."""
        if not self.success:
            return f"❌ File operation '{self.operation}' failed: {self.error}"
        return f"✅ [{self.operation}] {self.path}\n{self.output}".strip()


# ──────────────────────────────────────────────
# File Manager
# ──────────────────────────────────────────────

class FileManager:
    """
    Safe filesystem operations sandboxed to a workspace directory.

    All paths are resolved and validated against the workspace root
    before any operation is performed.
    """

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = (workspace or DEFAULT_WORKSPACE).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        logger.debug(f"FileManager workspace: {self.workspace}")

    # ──────────────────────────────────────────
    # Public dispatcher
    # ──────────────────────────────────────────

    async def execute(
        self,
        operation: str,
        path: str = "",
        content: str = "",
        destination: str = "",
    ) -> FileResult:
        """
        Dispatch a filesystem operation by name.

        Args:
            operation:   One of: read, write, append, delete, rename,
                         move, copy, list, search, mkdir.
            path:        Primary file/directory path.
            content:     Content to write (for write/append).
            destination: Target path (for rename/move/copy).

        Returns:
            FileResult with success status and output.
        """
        op = operation.lower().strip()
        logger.info(f"FileManager | op={op} path={path!r}")

        handlers = {
            "read":   self._read,
            "write":  self._write,
            "append": self._append,
            "delete": self._delete,
            "rename": self._rename,
            "move":   self._move,
            "copy":   self._copy,
            "list":   self._list,
            "search": self._search,
            "mkdir":  self._mkdir,
        }

        handler = handlers.get(op)
        if not handler:
            return FileResult(
                success=False,
                operation=op,
                error=f"Unknown operation '{op}'. "
                      f"Valid: {', '.join(handlers.keys())}",
            )

        try:
            return await handler(path=path, content=content, destination=destination)
        except Exception as e:
            logger.error(f"FileManager error [{op}]: {e}")
            return FileResult(success=False, operation=op, error=str(e))

    # ──────────────────────────────────────────
    # Operations
    # ──────────────────────────────────────────

    async def _read(self, path: str, **_) -> FileResult:
        """Read and return the contents of a text file."""
        p = self._resolve(path)
        if not p:
            return self._outside_error("read", path)
        if not p.exists():
            return FileResult(False, "read", str(p), error=f"File not found: {p.name}")
        if not p.is_file():
            return FileResult(False, "read", str(p), error=f"{p.name} is not a file.")

        size = p.stat().st_size
        if size > MAX_READ_BYTES:
            return FileResult(
                False, "read", str(p),
                error=f"File too large ({size} bytes). Max is {MAX_READ_BYTES} bytes."
            )

        content = p.read_text(encoding="utf-8", errors="replace")
        return FileResult(True, "read", str(p), output=content)

    async def _write(self, path: str, content: str = "", **_) -> FileResult:
        """Write content to a file, creating it if needed."""
        p = self._resolve(path)
        if not p:
            return self._outside_error("write", path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return FileResult(True, "write", str(p), output=f"Written {len(content)} chars.")

    async def _append(self, path: str, content: str = "", **_) -> FileResult:
        """Append content to an existing file."""
        p = self._resolve(path)
        if not p:
            return self._outside_error("append", path)
        with p.open("a", encoding="utf-8") as f:
            f.write(content)
        return FileResult(True, "append", str(p), output=f"Appended {len(content)} chars.")

    async def _delete(self, path: str, **_) -> FileResult:
        """Delete a file. Directories are not deleted for safety."""
        p = self._resolve(path)
        if not p:
            return self._outside_error("delete", path)
        if not p.exists():
            return FileResult(False, "delete", str(p), error="File not found.")
        if p.is_dir():
            return FileResult(
                False, "delete", str(p),
                error="Refusing to delete a directory. Remove files individually."
            )
        p.unlink()
        return FileResult(True, "delete", str(p), output=f"Deleted: {p.name}")

    async def _rename(self, path: str, destination: str = "", **_) -> FileResult:
        """Rename a file within the workspace."""
        p = self._resolve(path)
        d = self._resolve(destination)
        if not p:
            return self._outside_error("rename", path)
        if not d:
            return self._outside_error("rename", destination)
        if not p.exists():
            return FileResult(False, "rename", str(p), error="Source not found.")
        p.rename(d)
        return FileResult(True, "rename", str(p), output=f"Renamed to: {d.name}")

    async def _move(self, path: str, destination: str = "", **_) -> FileResult:
        """Move a file to a new location within the workspace."""
        p = self._resolve(path)
        d = self._resolve(destination)
        if not p or not d:
            return self._outside_error("move", path)
        if not p.exists():
            return FileResult(False, "move", str(p), error="Source not found.")
        shutil.move(str(p), str(d))
        return FileResult(True, "move", str(p), output=f"Moved to: {d}")

    async def _copy(self, path: str, destination: str = "", **_) -> FileResult:
        """Copy a file to a new location within the workspace."""
        p = self._resolve(path)
        d = self._resolve(destination)
        if not p or not d:
            return self._outside_error("copy", path)
        if not p.exists():
            return FileResult(False, "copy", str(p), error="Source not found.")
        shutil.copy2(str(p), str(d))
        return FileResult(True, "copy", str(p), output=f"Copied to: {d}")

    async def _list(self, path: str = "", **_) -> FileResult:
        """List the contents of a directory."""
        p = self._resolve(path) if path else self.workspace
        if not p:
            return self._outside_error("list", path)
        if not p.exists():
            return FileResult(False, "list", str(p), error="Directory not found.")
        if not p.is_dir():
            return FileResult(False, "list", str(p), error="Path is not a directory.")

        entries = sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name))
        lines = []
        for entry in entries:
            kind = "📁" if entry.is_dir() else "📄"
            size = f"{entry.stat().st_size:,} B" if entry.is_file() else ""
            lines.append(f"{kind} {entry.name}  {size}")

        output = "\n".join(lines) if lines else "(empty directory)"
        return FileResult(True, "list", str(p), output=output)

    async def _search(self, path: str = "", **_) -> FileResult:
        """Search for files matching a name pattern in the workspace."""
        pattern = path or "*"
        matches = list(self.workspace.rglob(f"*{pattern}*"))[:50]
        if not matches:
            return FileResult(
                True, "search", pattern,
                output=f"No files matching '{pattern}' found in workspace."
            )
        lines = [str(m.relative_to(self.workspace)) for m in matches]
        return FileResult(True, "search", pattern, output="\n".join(lines))

    async def _mkdir(self, path: str, **_) -> FileResult:
        """Create a new directory inside the workspace."""
        p = self._resolve(path)
        if not p:
            return self._outside_error("mkdir", path)
        p.mkdir(parents=True, exist_ok=True)
        return FileResult(True, "mkdir", str(p), output=f"Directory created: {p.name}")

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _resolve(self, path: str) -> Path | None:
        """
        Resolve a path relative to the workspace and validate it.

        Returns None if the resolved path escapes the workspace.
        """
        if not path:
            return self.workspace

        candidate = (self.workspace / path).resolve()
        try:
            candidate.relative_to(self.workspace)
            return candidate
        except ValueError:
            logger.warning(f"Path escape attempt blocked: {path!r}")
            return None

    def _outside_error(self, op: str, path: str) -> FileResult:
        return FileResult(
            success=False,
            operation=op,
            path=path,
            error=(
                f"Access denied: '{path}' is outside the allowed workspace "
                f"({self.workspace})."
            ),
        )
