"""
core/intent_classifier.py — Rule-based intent classifier for JARVIS.

Receives a raw user message and classifies it into one of the
supported intents, returning the intent name, confidence score,
and any extracted parameters for the tool dispatcher.

Intents:
    system_status   — Real CPU/RAM/disk/OS information about this machine
    open_path       — Open a known user directory (Downloads, Documents, …)
    terminal        — Execute a shell command
    filesystem      — File/directory operations
    launch_app      — Launch a desktop application
    write_document  — Create or edit a document
    clarify         — Request is incomplete; ask the user instead of guessing
    chat            — General conversation (no tool needed)
    unknown         — Could not classify

Design: Pure rule-based matching (regex + keyword scoring).
        No LLM required — fast, offline, deterministic.
        Phase 3 can swap this for an LLM-based classifier.
"""

import re
import shlex
import shutil
from dataclasses import dataclass, field
from enum import Enum

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Intent enum
# ──────────────────────────────────────────────

class Intent(str, Enum):
    SYSTEM_STATUS   = "system_status"
    OPEN_PATH       = "open_path"
    TERMINAL        = "terminal"
    FILESYSTEM      = "filesystem"
    LAUNCH_APP      = "launch_app"
    WRITE_DOCUMENT  = "write_document"
    CLARIFY         = "clarify"
    CHAT            = "chat"
    UNKNOWN         = "unknown"


# Intents that never dispatch a tool
_NON_TOOL_INTENTS = {Intent.CHAT, Intent.UNKNOWN}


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
        return self.intent not in _NON_TOOL_INTENTS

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
    (r"\b(ls|pwd|cd|mkdir|cat|echo|grep|chmod|ping|curl|wget|pip|git)\b", Intent.TERMINAL, 0.85),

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
# Deterministic priority rules
# ──────────────────────────────────────────────
#
# These run *before* the scoring rules. They exist so that requests about
# the machine itself ("check my disk space") can never be mistaken for a
# shell command, and so that incomplete requests ("open.") never reach the
# LLM where it would invent a target.

# Binaries that make a message an unambiguous raw shell command
_RAW_COMMAND_START = re.compile(
    r"^(ls|pwd|mkdir|cat|echo|grep|find|ping|curl|wget|git|pip|python|df|du|free|top|htop|uname|uptime|whoami)\b",
    re.IGNORECASE,
)

# Words that show the user wants a *reading* rather than an explanation
_STATUS_CONTEXT = re.compile(
    r"\b(check|checking|show|display|tell|give|get|report|monitor|status|"
    r"stats|state|health|usage|used|free|available|left|remaining|"
    r"how much|how many|how is|how's|hows|what is|what's|whats|my|current)\b",
    re.IGNORECASE,
)

# Explanatory questions are conversation, not a status reading
_EXPLANATORY = re.compile(
    r"\b(what is a|what's a|what are|explain|define|how does|how do)\b",
    re.IGNORECASE,
)

_TARGET = r"(?:pc|computer|machine|system|laptop|desktop)"

# (pattern, operation) — evaluated in order, first match wins
_SYSTEM_STATUS_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(disk|storage|hard\s?drive|hard\s?disk)\b", re.IGNORECASE), "disk"),
    (re.compile(r"\b(?:free|available)\s+space\b|\bspace\s+(?:left|free|available)\b", re.IGNORECASE), "disk"),
    (re.compile(r"\b(ram|memory)\b", re.IGNORECASE), "memory"),
    (re.compile(r"\b(cpu|processor)\b", re.IGNORECASE), "cpu"),
    (re.compile(r"\b(?:full\s+)?system\s+(?:status|info|information|state|health|stats|statistics|usage)\b", re.IGNORECASE), "full"),
    (re.compile(rf"\b{_TARGET}\s+(?:status|info|information|state|health|stats)\b", re.IGNORECASE), "full"),
    (re.compile(rf"\b(?:how\s+(?:is|are)|how's|hows)\s+(?:my|the)\s+{_TARGET}\b", re.IGNORECASE), "full"),
    (re.compile(rf"\bcheck\s+(?:on\s+)?(?:my|the|this)\s+{_TARGET}\b", re.IGNORECASE), "full"),
    (re.compile(r"\buptime\b", re.IGNORECASE), "full"),
]

# Known user directories → XDG-style folder name
_USER_DIR_ALIASES: dict[str, str] = {
    "downloads":  "downloads",
    "download":   "downloads",
    "documents":  "documents",
    "document":   "documents",
    "docs":       "documents",
    "desktop":    "desktop",
    "pictures":   "pictures",
    "picture":    "pictures",
    "photos":     "pictures",
    "music":      "music",
    "videos":     "videos",
    "video":      "videos",
    "home folder":    "home",
    "home directory": "home",
}

# "... in my downloads" / "... from the desktop"
_SCOPED_DIRECTORY = re.compile(
    r"\b(?:in|from|inside)\s+(?:my\s+|the\s+)?("
    + "|".join(sorted(_USER_DIR_ALIASES, key=len, reverse=True)).replace(" ", r"\s+")
    + r")\b"
)

_OPEN_VERB = re.compile(r"\b(open|show|browse|go to|display|list)\b", re.IGNORECASE)
_HAS_EXTENSION = re.compile(r"[\w~.-]+\.[A-Za-z0-9]{1,5}\b")

# Words dropped when working out what the user actually named
_TARGET_STOPWORDS = {
    "open", "show", "browse", "display", "list", "go", "to", "the", "my",
    "a", "an", "please", "folder", "directory", "dir", "up", "me", "jarvis",
    "home",
    "hey", "for", "in", "of",
}

# Shell builtins that shutil.which() cannot see
_SHELL_BUILTINS = {"cd", "echo", "pwd", "export", "source", "alias", "history"}

# Action verbs that require a target before anything can be executed
_BARE_ACTION_QUESTIONS = {
    "open":    "What would you like me to open?",
    "launch":  "What would you like me to launch?",
    "start":   "What would you like me to start?",
    "show":    "What would you like me to show you?",
    "run":     "What command would you like me to run?",
    "execute": "What command would you like me to execute?",
}


def _match_system_status(message: str) -> str | None:
    """Return the system-status operation for a message, or None."""
    if _EXPLANATORY.search(message):
        return None

    for pattern, operation in _SYSTEM_STATUS_RULES:
        if not pattern.search(message):
            continue
        # Component readings (cpu/ram/disk) need a status-ish context word so
        # that "the CPU was invented in 1971" stays conversation.
        if operation != "full" and not _STATUS_CONTEXT.search(message):
            return None
        return operation
    return None


def _match_user_directory(message: str) -> tuple[str, str] | None:
    """
    Return (directory, target) when the user asks to open a known folder.

    `target` is whatever else they named inside that folder ("" if nothing).
    Messages naming an explicit filename are left to the filesystem intent.
    """
    if not _OPEN_VERB.search(message) or _HAS_EXTENSION.search(message):
        return None

    lowered = message.lower()

    # "<something> in my downloads" names the folder last, the target first.
    scoped = _SCOPED_DIRECTORY.search(lowered)
    if scoped:
        alias = re.sub(r"\s+", " ", scoped.group(1))
        return _USER_DIR_ALIASES[alias], _target_words(lowered[:scoped.start()])

    for alias in ("home folder", "home directory"):
        index = lowered.find(alias)
        if index != -1:
            return "home", _target_words(lowered[index + len(alias):])

    for match in re.finditer(r"[a-z]+", lowered):
        directory = _USER_DIR_ALIASES.get(match.group())
        if directory:
            return directory, _target_words(lowered[match.end():])

    return None


def _target_words(text: str) -> str:
    """
    Words naming a file inside the folder the user asked for.

    Only the words positioned next to the folder count, and filler such as
    "can you" is dropped, so "can you open my downloads" names no file.
    """
    return " ".join(
        token for token in re.findall(r"[a-z]+", text)
        if token not in _TARGET_STOPWORDS
    ).strip()


def _match_bare_action(message: str) -> str | None:
    """Return a clarification question when an action verb has no target."""
    tokens = re.findall(r"[a-z']+", message.lower())
    verbs = [t for t in tokens if t in _BARE_ACTION_QUESTIONS]
    if len(verbs) != 1:
        return None
    if any(t not in _TARGET_STOPWORDS for t in tokens if t not in _BARE_ACTION_QUESTIONS):
        return None
    return _BARE_ACTION_QUESTIONS[verbs[0]]


# ──────────────────────────────────────────────
# Parameter extractors
# ──────────────────────────────────────────────

def _is_executable_command(command: str) -> bool:
    """
    Return True only when the first token is something that can be run.

    Transcribed prose ("a command", "the systems that does") must never be
    handed to the shell just because it followed the word "run".
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    if not tokens:
        return False
    return tokens[0] in _SHELL_BUILTINS or shutil.which(tokens[0]) is not None


def _extract_terminal_params(message: str) -> dict:
    """Try to extract a shell command from the message."""
    # Pattern: "run <command>" or "execute <command>"
    m = re.search(
        r"\b(?:run|execute|bash|shell|command|cmd)\b[:\s]+(.+)",
        message, re.IGNORECASE
    )
    if m:
        candidate = m.group(1).strip()
        return {"command": candidate if _is_executable_command(candidate) else ""}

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


def _extract_system_status_params(message: str) -> dict:
    """Resolve which system reading the user asked for."""
    return {"operation": _match_system_status(message) or "full"}


def _extract_open_path_params(message: str) -> dict:
    """Resolve the user directory (and optional target inside it)."""
    match = _match_user_directory(message)
    if not match:
        return {"directory": "", "target": ""}
    directory, target = match
    return {"directory": directory, "target": target}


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

        priority = self._match_priority_rules(message)
        if priority:
            logger.debug(f"Classifier (priority): {priority}")
            return priority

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

        # An action intent without its required parameter must ask rather than
        # let the LLM invent a command, an app, or a filename.
        missing = self._missing_required_param(best_intent, params)
        if missing:
            return ClassificationResult(
                intent=Intent.CLARIFY,
                confidence=confidence,
                params={"question": missing},
                raw=message,
            )

        result = ClassificationResult(
            intent=best_intent,
            confidence=confidence,
            params=params,
            raw=message,
        )
        logger.debug(f"Classifier: {result}")
        return result

    def _match_priority_rules(self, message: str) -> ClassificationResult | None:
        """Apply the deterministic rules that outrank keyword scoring."""
        # A raw shell command is unambiguous and stays a terminal command.
        if _RAW_COMMAND_START.match(message):
            return ClassificationResult(
                intent=Intent.TERMINAL,
                confidence=0.95,
                params={"command": message},
                raw=message,
            )

        operation = _match_system_status(message)
        if operation:
            return ClassificationResult(
                intent=Intent.SYSTEM_STATUS,
                confidence=0.95,
                params={"operation": operation},
                raw=message,
            )

        directory = _match_user_directory(message)
        if directory:
            return ClassificationResult(
                intent=Intent.OPEN_PATH,
                confidence=0.9,
                params={"directory": directory[0], "target": directory[1]},
                raw=message,
            )

        question = _match_bare_action(message)
        if question:
            return ClassificationResult(
                intent=Intent.CLARIFY,
                confidence=0.95,
                params={"question": question},
                raw=message,
            )

        return None

    def _missing_required_param(self, intent: Intent, params: dict) -> str | None:
        """Return a clarification question if a required parameter is absent."""
        required = {
            Intent.TERMINAL:   ("command", "What command would you like me to run?"),
            Intent.LAUNCH_APP: ("app", "What would you like me to open?"),
            Intent.FILESYSTEM: ("operation", "Which file operation would you like me to perform?"),
        }
        entry = required.get(intent)
        if not entry:
            return None
        key, question = entry
        return question if not params.get(key, "").strip() else None

    def _extract_params(self, intent: Intent, message: str) -> dict:
        """Run the appropriate parameter extractor for the intent."""
        extractors = {
            Intent.SYSTEM_STATUS:  _extract_system_status_params,
            Intent.OPEN_PATH:      _extract_open_path_params,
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
