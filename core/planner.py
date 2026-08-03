"""
core/planner.py — Multi-step task planner for JARVIS.

Breaks a single user request into an ordered list of executable
steps, each targeting a specific tool and action.

Phase 4 uses LLM-assisted planning with a rule-based fallback.
Phase 5 will add parallel execution and dependency graphs.

Flow:
    User request → Planner → [Step, Step, Step] → AgentExecutor
"""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Step status
# ──────────────────────────────────────────────

class StepStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    DONE      = "done"
    FAILED    = "failed"
    SKIPPED   = "skipped"


# ──────────────────────────────────────────────
# Plan step
# ──────────────────────────────────────────────

@dataclass
class PlanStep:
    """
    A single executable step in a plan.

    Attributes:
        index:       Position in the plan (0-based).
        tool:        Tool name to invoke (e.g. "file_manager").
        action:      Action within the tool (e.g. "mkdir").
        params:      Parameters for the tool action.
        description: Human-readable description of the step.
        depends_on:  Indices of steps that must complete first.
        status:      Current execution status.
        result:      Output from tool execution.
        error:       Error message if step failed.
    """
    index:       int
    tool:        str
    action:      str
    params:      dict          = field(default_factory=dict)
    description: str           = ""
    depends_on:  list[int]     = field(default_factory=list)
    status:      StepStatus    = StepStatus.PENDING
    result:      str           = ""
    error:       str           = ""

    def to_dict(self) -> dict:
        return {
            "index":       self.index,
            "tool":        self.tool,
            "action":      self.action,
            "params":      self.params,
            "description": self.description,
            "depends_on":  self.depends_on,
            "status":      self.status.value,
            "result":      self.result,
            "error":       self.error,
        }


# ──────────────────────────────────────────────
# Plan
# ──────────────────────────────────────────────

@dataclass
class Plan:
    """
    A complete execution plan for a user request.

    Attributes:
        request:    The original user message.
        steps:      Ordered list of steps to execute.
        context:    Any shared context across steps.
    """
    request: str
    steps:   list[PlanStep]    = field(default_factory=list)
    context: dict[str, Any]    = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.steps)

    @property
    def pending(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status == StepStatus.PENDING]

    @property
    def done(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status == StepStatus.DONE]

    @property
    def failed(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status == StepStatus.FAILED]

    @property
    def is_complete(self) -> bool:
        return all(
            s.status in {StepStatus.DONE, StepStatus.FAILED, StepStatus.SKIPPED}
            for s in self.steps
        )

    def summary(self) -> str:
        lines = [f"Plan for: {self.request!r} ({self.total} steps)"]
        for step in self.steps:
            icon = {
                StepStatus.PENDING: "⏳",
                StepStatus.RUNNING: "🔄",
                StepStatus.DONE:    "✅",
                StepStatus.FAILED:  "❌",
                StepStatus.SKIPPED: "⏭",
            }.get(step.status, "?")
            lines.append(
                f"  {icon} [{step.index}] {step.tool}.{step.action} — {step.description}"
            )
        return "\n".join(lines)


# ──────────────────────────────────────────────
# Rule-based patterns
# ──────────────────────────────────────────────

# Patterns that indicate multi-step tasks
_MULTI_STEP_PATTERNS = [
    (r"\bcreate\b.{0,30}\bfolder\b.{0,50}\b(and|then|also)\b", True),
    (r"\b(first|then|after that|finally|next)\b", True),
    (r"\band (open|launch|create|write|run)\b", True),
    (r"\b(setup|set up|initialize|bootstrap)\b.{0,30}\bproject\b", True),
]

# Known single-step patterns → (tool, action, param_key)
_SINGLE_STEP_RULES: list[tuple[str, str, str, str]] = [
    # (pattern, tool, action, description)
    (r"\b(mkdir|create folder|make folder|make directory)\b", "file_manager", "mkdir", "Create directory"),
    (r"\b(create|write|make)\b.{0,20}\b(file|txt|md|doc)\b",  "file_manager", "write", "Create file"),
    (r"\b(read|open|show|cat)\b.{0,20}\bfile\b",               "file_manager", "read",  "Read file"),
    (r"\b(delete|remove)\b.{0,20}\bfile\b",                    "file_manager", "delete","Delete file"),
    (r"\b(list|ls)\b.{0,20}\bfile\b",                          "file_manager", "list",  "List files"),
    (r"\brun\b.{0,30}\bcommand\b",                              "terminal",     "run",   "Execute command"),
    (r"\b(open|launch|start)\b.{0,30}\b(vscode|code|chrome|firefox|terminal|calculator)\b",
                                                                "app_launcher", "open",  "Launch application"),
    (r"\b(write|create|generate)\b.{0,30}\b(document|report|essay|note|markdown|docx)\b",
                                                                "document_writer","create","Write document"),
    (r"\b(cpu|ram|memory|disk|battery|temperature|system|uptime|processes)\b",
                                                                "system_monitor","status","Get system stats"),
    (r"\b(search|google|look up|find online|web search)\b",     "web_search",   "search","Search the web"),
]


# ──────────────────────────────────────────────
# Planner
# ──────────────────────────────────────────────

class Planner:
    """
    Breaks user requests into ordered execution plans.

    Uses LLM-assisted planning when an LLM is available,
    with a rule-based fallback for simple requests.
    """

    def __init__(self, llm=None) -> None:
        """
        Args:
            llm: Optional LLM provider instance for AI-assisted planning.
                 If None, falls back to rule-based planning.
        """
        self._llm = llm
        logger.info(f"Planner ready | llm={'yes' if llm else 'rule-based fallback'}")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def plan(self, request: str) -> Plan:
        """
        Generate an execution plan for a user request.

        Tries LLM planning first, falls back to rule-based.

        Args:
            request: The raw user message.

        Returns:
            A Plan with ordered PlanSteps.
        """
        logger.info(f"Planning: {request!r}")

        if self._llm and self._is_complex(request):
            try:
                plan = await self._llm_plan(request)
                if plan.steps:
                    logger.info(f"LLM plan: {plan.total} steps")
                    return plan
            except Exception as e:
                logger.warning(f"LLM planning failed, using rules: {e}")

        plan = self._rule_plan(request)
        logger.info(f"Rule plan: {plan.total} steps")
        return plan

    # ──────────────────────────────────────────
    # LLM-assisted planning
    # ──────────────────────────────────────────

    async def _llm_plan(self, request: str) -> Plan:
        """Ask the LLM to decompose the request into steps."""

        prompt = f"""You are JARVIS task planner. Break this request into steps.

Available tools: file_manager, terminal, app_launcher, document_writer, system_monitor, web_search

Request: "{request}"

Respond ONLY with a JSON array. Example:
[
  {{"tool": "file_manager", "action": "mkdir", "params": {{"path": "MyFolder"}}, "description": "Create folder"}},
  {{"tool": "document_writer", "action": "create", "params": {{"filename": "README", "format": "md"}}, "description": "Create README"}}
]

Rules:
- Only use the listed tools
- Keep steps minimal and focused
- Order steps by dependency
- Return ONLY the JSON array, no explanation"""

        response = await self._llm.complete(prompt, history=[])
        return self._parse_llm_response(request, response)

    def _parse_llm_response(self, request: str, response: str) -> Plan:
        """Parse JSON steps from LLM response."""
        # Extract JSON array from response
        match = re.search(r'\[.*?\]', response, re.DOTALL)
        if not match:
            return Plan(request=request)

        try:
            raw_steps = json.loads(match.group())
            steps = []
            for i, raw in enumerate(raw_steps):
                steps.append(PlanStep(
                    index=i,
                    tool=raw.get("tool", ""),
                    action=raw.get("action", ""),
                    params=raw.get("params", {}),
                    description=raw.get("description", f"Step {i+1}"),
                ))
            return Plan(request=request, steps=steps)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Could not parse LLM plan: {e}")
            return Plan(request=request)

    # ──────────────────────────────────────────
    # Rule-based planning
    # ──────────────────────────────────────────

    def _rule_plan(self, request: str) -> Plan:
        """Generate a plan using regex rules — no LLM needed."""
        steps: list[PlanStep] = []
        req_lower = request.lower()

        for i, (pattern, tool, action, description) in enumerate(_SINGLE_STEP_RULES):
            if re.search(pattern, req_lower, re.IGNORECASE):
                params = self._extract_params(tool, action, request)
                steps.append(PlanStep(
                    index=len(steps),
                    tool=tool,
                    action=action,
                    params=params,
                    description=description,
                ))

        # Deduplicate by tool+action
        seen: set[tuple] = set()
        unique: list[PlanStep] = []
        for step in steps:
            key = (step.tool, step.action)
            if key not in seen:
                seen.add(key)
                step.index = len(unique)
                unique.append(step)

        return Plan(request=request, steps=unique)

    def _extract_params(self, tool: str, action: str, request: str) -> dict:
        """Extract basic parameters from the request text."""
        params: dict = {}

        # Extract quoted strings as path/filename
        quoted = re.search(r'["\']([^"\']+)["\']', request)
        if quoted:
            if tool == "file_manager":
                params["path"] = quoted.group(1)
            elif tool == "document_writer":
                params["filename"] = quoted.group(1)
            elif tool == "app_launcher":
                params["app"] = quoted.group(1)
            elif tool == "web_search":
                params["query"] = quoted.group(1)

        # Extract folder/file name after keywords
        if not params:
            m = re.search(
                r'\b(?:folder|directory|file|doc|document|named?|called?)\s+["\']?(\w[\w\s\-\.]*)["\']?',
                request, re.IGNORECASE
            )
            if m:
                name = m.group(1).strip()
                if tool == "file_manager":
                    params["path"] = name
                elif tool == "document_writer":
                    params["filename"] = name

        # Web search query — use the full request minus trigger words
        if tool == "web_search" and "query" not in params:
            query = re.sub(
                r'\b(search|google|look up|find online|web search|for)\b', '',
                request, flags=re.IGNORECASE
            ).strip()
            params["query"] = query

        return params

    def _is_complex(self, request: str) -> bool:
        """Return True if the request likely needs multi-step planning."""
        for pattern, _ in _MULTI_STEP_PATTERNS:
            if re.search(pattern, request, re.IGNORECASE):
                return True
        return False


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

planner = Planner()
