"""
core/intent_classifier.py — Rule-based intent classifier for JARVIS.

Receives a raw user message and classifies it into one of the
supported intents, returning the intent name, confidence score,
and any extracted parameters for the tool dispatcher.

Intents:
    terminal        — Execute a shell command
    filesystem      — File/directory operations
    launch_app      — Launch a desktop application
    write_document  — Create or edit a document
    chat            — General conversation (no tool needed)
    unknown         — Could not classify

Design: Pure rule-based matching (regex + keyword scoring).
        No LLM required — fast, offline, deterministic.
        Phase 3 can swap this for an LLM-based classifier.
"""

import re
from dataclasses import dataclass, field
from enum import Enum

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Intent enum
# ──────────────────────────────────────────────

class Intent(str, Enum):
    TERMINAL        = "terminal"
    FILESYSTEM      = "filesystem"
    LAUNCH_APP      = "launch_app"
    WRITE_DOCUMENT  = "write_document"
    CHAT            = "chat"
    UNKNOWN         = "unknown"


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class ClassificationResult:
    """
    Result returned by the intent classifier.

    Attributes:
        intent:     The detected intent.
        confidence: Score between 0.0 and 1.0.
        params:     Extracted parameters for the tool.
        raw:        The original user message.
    """
    intent:     Intent
    confidence: float
    params:     dict = field(default_factory=dict)
    raw:        str  = ""

    def is_tool_intent(self) -> bool:
        """Return True if a tool should be dispatched."""
        return self.intent not in {Intent.CHAT, Intent.UNKNOWN}

    def __str__(self) -> str:
        return (
            f"Intent({self.intent.value}, "
            f"confidence={self.confidence:.2f}, "
            f"params={self.params})"
        )


# ──────────────────────────────────────────────
# Keyword rules
# ──────────────────────────────────────────────

# Each entry: (pattern, intent, base_confidence, param_extractor_key)
_RULES: list[tuple[str, Intent, float]] = [

    # ── Terminal ──────────────────────────────
    (r"\b(run|execute|terminal|shell|command|bash|cmd)\b", Intent.TERMINAL, 0.7),
    (r"\b(ls|pwd|cd|mkdir|cat|echo|grep|find|chmod|ping|curl|wget|pip|git)\b", Intent.TERMINAL, 0.85),
    (r"^[a-z_\-]+\s+[\w./-]", Intent.TERMINAL, 0.6),  # looks like a command

    # ── Filesystem ────────────────────────────
    (r"\b(read|open|show me|display|print)\b.{0,20}\b(file|document|txt|log|json|csv)\b", Intent.FILESYSTEM, 0.8),
    (r"\b(write|save|create|make)\b.{0,20}\b(file|folder|directory|dir)\b", Intent.FILESYSTEM, 0.8),
    (r"\b(delete|remove|trash)\b.{0,20}\b(file|folder)\b", Intent.FILESYSTEM, 0.85),
    (r"\b(rename|move|copy|list|search)\b.{0,20}\b(file|folder|directory)\b", Intent.FILESYSTEM, 0.8),
    (r"\b(append|add to)\b.{0,20}\b(file)\b", Intent.FILESYSTEM, 0.75),
    (r"\b(what files|list files|show files|ls)\b", Intent.FILESYSTEM, 0.7),

    # ── App Launcher ──────────────────────────
    (r"\b(open|launch|start|run)\b.{0,30}\b(vscode|vs code|code|chrome|firefox|browser|terminal|nautilus|file manager|calculator|libreoffice|writer|calc)\b", Intent.LAUNCH_APP, 0.9),
    (r"\b(open|launch|start)\b.{0,20}\b(app|application|program|software)\b", Intent.LAUNCH_APP, 0.7),

    # ── Document Writer ───────────────────────
    (r"\b(write|create|generate|make)\b.{0,30}\b(document|doc|report|essay|letter|note|markdown|md|docx|txt)\b", Intent.WRITE_DOCUMENT, 0.85),
    (r"\b(draft|compose|prepare)\b.{0,20}\b(document|report|letter|note)\b", Intent.WRITE_DOCUMENT, 0.8),
    (r"\b(save|export)\b.{0,20}\b(as|to)\b.{0,20}\b(docx|markdown|md|txt)\b", Intent.WRITE_DOCUMENT, 0.8),

    # ── Chat (general) ────────────────────────
    (r"\b(what is|who is|explain|tell me|how does|why|when|where|define)\b", Intent.CHAT, 0.6),
    (r"\b(hello|hi|hey|thanks|thank you|good morning|good night)\b", Intent.CHAT, 0.9),
]

# Precompile patterns for performance
_COMPILED_RULES = [
    (re.compile(pattern, re.IGNORECASE), intent, confidence)
    for pattern, intent, confidence in _RULES
]


# ──────────────────────────────────────────────
# Parameter extractors
# ──────────────────────────────────────────────

def _extract_terminal_params(message: str) -> dict:
    """Try to extract a shell command from the message."""
    # Pattern: "run <command>" or "execute <command>"
    m = re.search(
        r"\b(?:run|execute|bash|shell|command|cmd)\b[:\s]+(.+)",
        message, re.IGNORECASE
    )
    if m:
        return {"command": m.group(1).strip()}

    # If message looks like a raw command (starts with known binaries)
    raw_cmd = re.match(
        r"^(ls|pwd|mkdir|cat|echo|grep|find|ping|curl|wget|git|pip|python)\b(.*)$",
        message.strip(), re.IGNORECASE
    )
    if raw_cmd:
        return {"command": message.strip()}

    return {"command": ""}


def _extract_filesystem_params(message: str) -> dict:
    """Extract operation type and file path from the message."""
    params: dict = {"operation": "", "path": "", "content": ""}

    # Detect operation
    op_map = {
        "read":   r"\b(read|open|show|display|print|cat)\b",
        "write":  r"\b(write|save|create|make|new)\b",
        "delete": r"\b(delete|remove|trash)\b",
        "list":   r"\b(list|ls|show files|what files)\b",
        "rename": r"\b(rename)\b",
        "move":   r"\b(move|mv)\b",
        "copy":   r"\b(copy|cp)\b",
        "append": r"\b(append|add to)\b",
        "search": r"\b(search|find|locate)\b",
        "mkdir":  r"\b(create folder|make folder|mkdir|make directory)\b",
    }
    for op, pattern in op_map.items():
        if re.search(pattern, message, re.IGNORECASE):
            params["operation"] = op
            break

    # Extract file path (quoted or bare word with extension)
    quoted = re.search(r'["\']([^"\']+)["\']', message)
    if quoted:
        params["path"] = quoted.group(1)
    else:
        path_match = re.search(r'[\w./~-]+\.[\w]{1,5}', message)
        if path_match:
            params["path"] = path_match.group(0)

    return params


def _extract_app_params(message: str) -> dict:
    """Extract the application name from the message."""
    app_keywords = {
        "vscode": ["vscode", "vs code", "code", "visual studio"],
        "chrome": ["chrome", "google chrome"],
        "firefox": ["firefox", "mozilla"],
        "terminal": ["terminal", "konsole", "xterm"],
        "nautilus": ["nautilus", "file manager", "files"],
        "calculator": ["calculator", "calc", "gnome-calculator"],
        "libreoffice-writer": ["libreoffice writer", "writer"],
        "libreoffice-calc": ["libreoffice calc", "spreadsheet"],
    }
    msg_lower = message.lower()
    for app_id, keywords in app_keywords.items():
        for kw in keywords:
            if kw in msg_lower:
                return {"app": app_id}
    return {"app": ""}


def _extract_document_params(message: str) -> dict:
    """Extract document type, filename, and content hint."""
    params: dict = {"format": "txt", "filename": "", "content": ""}

    # Detect format
    if re.search(r"\b(docx|word)\b", message, re.IGNORECASE):
        params["format"] = "docx"
    elif re.search(r"\b(markdown|md)\b", message, re.IGNORECASE):
        params["format"] = "md"
    else:
        params["format"] = "txt"

    # Extract filename if quoted
    quoted = re.search(r'["\']([^"\']+)["\']', message)
    if quoted:
        params["filename"] = quoted.group(1)

    return params


# ──────────────────────────────────────────────
# Classifier
# ──────────────────────────────────────────────

class IntentClassifier:
    """
    Rule-based intent classifier for JARVIS.

    Scores each message against a set of regex rules, picks the
    highest-scoring intent, then runs a targeted parameter extractor.
    """

    def classify(self, message: str) -> ClassificationResult:
        """
        Classify a user message into an intent.

        Args:
            message: Raw user input string.

        Returns:
            ClassificationResult with intent, confidence, and params.
        """
        message = message.strip()
        if not message:
            return ClassificationResult(
                intent=Intent.UNKNOWN, confidence=0.0, raw=message
            )

        # Score each intent
        scores: dict[Intent, float] = {}
        for pattern, intent, base_conf in _COMPILED_RULES:
            if pattern.search(message):
                # Accumulate scores; cap at 0.95
                scores[intent] = min(0.95, scores.get(intent, 0.0) + base_conf)

        if not scores:
            result = ClassificationResult(
                intent=Intent.UNKNOWN, confidence=0.3, raw=message
            )
            logger.debug(f"Classifier: no match → {result}")
            return result

        # Pick the highest scoring intent
        best_intent = max(scores, key=lambda i: scores[i])
        confidence = min(scores[best_intent], 0.95)

        # Extract parameters for the winning intent
        params = self._extract_params(best_intent, message)

        result = ClassificationResult(
            intent=best_intent,
            confidence=confidence,
            params=params,
            raw=message,
        )
        logger.debug(f"Classifier: {result}")
        return result

    def _extract_params(self, intent: Intent, message: str) -> dict:
        """Run the appropriate parameter extractor for the intent."""
        extractors = {
            Intent.TERMINAL:       _extract_terminal_params,
            Intent.FILESYSTEM:     _extract_filesystem_params,
            Intent.LAUNCH_APP:     _extract_app_params,
            Intent.WRITE_DOCUMENT: _extract_document_params,
        }
        extractor = extractors.get(intent)
        return extractor(message) if extractor else {}


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

classifier = IntentClassifier()
