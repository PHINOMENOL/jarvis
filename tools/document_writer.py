"""
tools/document_writer.py — Document generation tool for JARVIS.

Creates TXT, Markdown, and DOCX documents inside the workspace.
Uses python-docx for DOCX support.

Install python-docx if needed:
    pip install python-docx
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_WORKSPACE = Path.home() / "jarvis_workspace" / "documents"
SUPPORTED_FORMATS = {"txt", "md", "docx"}


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class DocumentResult:
    """
    Result from a document operation.

    Attributes:
        success:  Whether the operation succeeded.
        path:     Full path to the created/modified document.
        operation: What was done (create, append, save).
        error:    Error message if failed.
    """
    success:   bool
    path:      str  = ""
    operation: str  = ""
    error:     str  = ""

    def to_string(self) -> str:
        """Format result for the LLM prompt."""
        if not self.success:
            return f"❌ Document operation failed: {self.error}"
        return f"✅ Document {self.operation}: {self.path}"


# ──────────────────────────────────────────────
# Document Writer
# ──────────────────────────────────────────────

class DocumentWriter:
    """
    Creates and edits documents in TXT, Markdown, and DOCX formats.

    All files are saved inside the workspace/documents directory.
    """

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = (workspace or DEFAULT_WORKSPACE).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        logger.debug(f"DocumentWriter workspace: {self.workspace}")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def create(
        self,
        content: str = "",
        filename: str = "",
        fmt: str = "txt",
    ) -> DocumentResult:
        """
        Create a new document with optional content.

        Args:
            content:  Text content to write into the document.
            filename: Desired filename (without extension if fmt given).
            fmt:      Format: 'txt', 'md', or 'docx'.

        Returns:
            DocumentResult with the saved file path.
        """
        fmt = fmt.lower().strip()
        if fmt not in SUPPORTED_FORMATS:
            return DocumentResult(
                success=False,
                operation="create",
                error=f"Unsupported format '{fmt}'. Use: {', '.join(SUPPORTED_FORMATS)}",
            )

        path = self._resolve_path(filename, fmt)

        logger.info(f"DocumentWriter: creating {path}")

        try:
            if fmt == "docx":
                return await asyncio.get_event_loop().run_in_executor(
                    None, self._create_docx, path, content
                )
            else:
                return self._create_text(path, content, fmt)
        except Exception as e:
            logger.error(f"Document create error: {e}")
            return DocumentResult(success=False, operation="create", error=str(e))

    async def append_document(self, filename: str, content: str) -> DocumentResult:
        """
        Append content to an existing document.

        Args:
            filename: Name of the existing file in workspace.
            content:  Text to append.

        Returns:
            DocumentResult with operation status.
        """
        path = (self.workspace / filename).resolve()

        if not str(path).startswith(str(self.workspace)):
            return DocumentResult(
                success=False, operation="append",
                error="Access denied: path outside workspace."
            )

        if not path.exists():
            return DocumentResult(
                success=False, operation="append",
                error=f"File not found: {filename}"
            )

        try:
            suffix = path.suffix.lower()
            if suffix == ".docx":
                return await asyncio.get_event_loop().run_in_executor(
                    None, self._append_docx, path, content
                )
            else:
                with path.open("a", encoding="utf-8") as f:
                    f.write(f"\n{content}")
                return DocumentResult(
                    success=True, operation="append", path=str(path)
                )
        except Exception as e:
            logger.error(f"Document append error: {e}")
            return DocumentResult(success=False, operation="append", error=str(e))

    async def save_document(self, filename: str, content: str, fmt: str = "txt") -> DocumentResult:
        """
        Save (overwrite) a document with new content.

        Args:
            filename: Target filename.
            content:  Full content to write.
            fmt:      File format.

        Returns:
            DocumentResult with the saved file path.
        """
        return await self.create(content=content, filename=filename, fmt=fmt)

    def list_documents(self) -> list[dict]:
        """List all documents in the workspace."""
        docs = []
        for f in sorted(self.workspace.rglob("*")):
            if f.is_file():
                stat = f.stat()
                docs.append({
                    "name":     f.name,
                    "path":     str(f),
                    "size":     stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                })
        return docs

    # ──────────────────────────────────────────
    # Format-specific writers
    # ──────────────────────────────────────────

    def _create_text(self, path: Path, content: str, fmt: str) -> DocumentResult:
        """Write a plain text or Markdown file."""
        header = self._text_header(path.stem, fmt)
        full_content = f"{header}{content}" if content else header
        path.write_text(full_content, encoding="utf-8")
        return DocumentResult(success=True, operation="created", path=str(path))

    def _create_docx(self, path: Path, content: str) -> DocumentResult:
        """Create a DOCX file using python-docx."""
        try:
            from docx import Document
            from docx.shared import Pt
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            return DocumentResult(
                success=False,
                operation="create",
                error=(
                    "python-docx is not installed. "
                    "Run: pip install python-docx"
                ),
            )

        doc = Document()

        # Title
        title = doc.add_heading(path.stem.replace("_", " ").title(), level=1)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Metadata paragraph
        meta = doc.add_paragraph()
        meta.add_run(
            f"Created by JARVIS — {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        ).font.size = Pt(9)
        meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

        doc.add_paragraph()  # spacer

        # Content
        if content:
            for line in content.split("\n"):
                doc.add_paragraph(line)

        doc.save(str(path))
        return DocumentResult(success=True, operation="created", path=str(path))

    def _append_docx(self, path: Path, content: str) -> DocumentResult:
        """Append paragraphs to an existing DOCX file."""
        try:
            from docx import Document
        except ImportError:
            return DocumentResult(
                success=False, operation="append",
                error="python-docx is not installed. Run: pip install python-docx"
            )

        doc = Document(str(path))
        for line in content.split("\n"):
            doc.add_paragraph(line)
        doc.save(str(path))
        return DocumentResult(success=True, operation="appended", path=str(path))

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _resolve_path(self, filename: str, fmt: str) -> Path:
        """
        Resolve the output file path.

        Auto-generates a timestamped filename if none is provided.
        Ensures the correct extension is applied.
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"document_{timestamp}"

        # Strip any existing extension then apply the correct one
        stem = Path(filename).stem
        return self.workspace / f"{stem}.{fmt}"

    def _text_header(self, title: str, fmt: str) -> str:
        """Generate a file header for TXT/MD documents."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        if fmt == "md":
            return f"# {title.replace('_', ' ').title()}\n\n*Created by JARVIS — {now}*\n\n"
        return f"{title.upper()}\nCreated by JARVIS — {now}\n{'─' * 40}\n\n"
