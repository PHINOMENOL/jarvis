"""
core/agent.py — Autonomous agent executor for JARVIS.

Executes plans produced by the Planner, step by step.
Handles failures gracefully, logs every action, and returns
a structured execution report.

Flow:
    Plan → AgentExecutor → [execute step 1 → step 2 → ...] → Report
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from rich.console import Console

from core.logger import get_logger
from core.planner import Plan, PlanStep, StepStatus

logger = get_logger(__name__)
console = Console()


# ──────────────────────────────────────────────
# Execution report
# ──────────────────────────────────────────────

@dataclass
class ExecutionReport:
    """
    Full report of an agent execution run.

    Attributes:
        plan:        The plan that was executed.
        started_at:  ISO timestamp of execution start.
        finished_at: ISO timestamp of execution end.
        success:     True if all steps completed without failure.
        summary:     Human-readable execution summary.
        outputs:     Combined tool outputs from all steps.
    """
    plan:        Plan
    started_at:  str           = ""
    finished_at: str           = ""
    success:     bool          = False
    outputs:     list[str]     = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        try:
            start = datetime.fromisoformat(self.started_at)
            end   = datetime.fromisoformat(self.finished_at)
            return (end - start).total_seconds()
        except Exception:
            return 0.0

    def to_prompt_fragment(self) -> str:
        """
        Format the execution results for injection into the LLM prompt.
        Gives the LLM context about what was done so it can explain it.
        """
        parts = [f"[Agent Execution — {self.plan.total} steps]"]
        for step in self.plan.steps:
            icon = "✅" if step.status == StepStatus.DONE else "❌"
            parts.append(f"{icon} {step.tool}.{step.action}: {step.result or step.error}")
        parts.append(f"[Duration: {self.duration_seconds:.1f}s]")
        return "\n".join(parts)

    def to_string(self) -> str:
        return self.plan.summary()


# ──────────────────────────────────────────────
# Agent Executor
# ──────────────────────────────────────────────

class AgentExecutor:
    """
    Executes a Plan produced by the Planner.

    Runs steps sequentially, respects dependencies,
    handles failures, and produces a full ExecutionReport.

    Design:
      - Never crashes on individual step failure.
      - Skips steps whose dependencies failed.
      - Logs every transition.
      - Delegates tool calls to ToolDispatcher.
    """

    def __init__(self, permission_manager=None) -> None:
        """
        Args:
            permission_manager: Optional PermissionManager for sensitive ops.
        """
        self._permission_manager = permission_manager
        logger.info("AgentExecutor ready")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def execute(self, plan: Plan) -> ExecutionReport:
        """
        Execute a Plan step by step.

        Args:
            plan: The Plan to execute.

        Returns:
            ExecutionReport with per-step results.
        """
        report = ExecutionReport(
            plan=plan,
            started_at=datetime.utcnow().isoformat(),
        )

        if not plan.steps:
            report.finished_at = datetime.utcnow().isoformat()
            report.success = True
            return report

        console.print(f"\n[bold cyan]🤖 Agent:[/bold cyan] Executing {plan.total}-step plan...")
        logger.info(f"Agent executing plan: {plan.total} steps for {plan.request!r}")

        for step in plan.steps:
            # Check dependencies
            if not self._dependencies_met(step, plan):
                step.status = StepStatus.SKIPPED
                step.error  = "Skipped: dependency failed."
                logger.warning(f"Step {step.index} skipped — dependency not met.")
                console.print(f"  [yellow]⏭ Skipped:[/yellow] {step.description}")
                continue

            # Execute the step
            await self._execute_step(step)
            report.outputs.append(step.result or step.error)

            # Show progress
            if step.status == StepStatus.DONE:
                console.print(f"  [green]✅ Done:[/green] {step.description}")
            else:
                console.print(f"  [red]❌ Failed:[/red] {step.description} — {step.error}")

        report.finished_at = datetime.utcnow().isoformat()
        report.success     = len(plan.failed) == 0
        logger.info(
            f"Agent done | success={report.success} "
            f"done={len(plan.done)} failed={len(plan.failed)} "
            f"duration={report.duration_seconds:.1f}s"
        )

        console.print(
            f"\n[bold]Agent complete:[/bold] "
            f"{len(plan.done)}/{plan.total} steps succeeded "
            f"in {report.duration_seconds:.1f}s"
        )
        return report

    # ──────────────────────────────────────────
    # Step execution
    # ──────────────────────────────────────────

    async def _execute_step(self, step: PlanStep) -> None:
        """
        Execute a single plan step.

        Asks for permission if required, then dispatches
        the tool call and stores the result on the step.

        Args:
            step: The PlanStep to execute.
        """
        step.status = StepStatus.RUNNING
        logger.info(
            f"Step {step.index}: {step.tool}.{step.action} | params={step.params}"
        )

        # Permission check for sensitive operations
        if self._requires_permission(step):
            allowed = await self._request_permission(step)
            if not allowed:
                step.status = StepStatus.SKIPPED
                step.error  = "User denied permission."
                logger.info(f"Step {step.index} denied by user.")
                return

        try:
            result = await self._dispatch(step)
            step.result = result
            step.status = StepStatus.DONE
            logger.info(f"Step {step.index} done: {result[:80]!r}")

        except Exception as e:
            step.error  = str(e)
            step.status = StepStatus.FAILED
            logger.error(f"Step {step.index} failed: {e}")

    async def _dispatch(self, step: PlanStep) -> str:
        """
        Route a step to the correct tool and execute it.

        Args:
            step: The step to dispatch.

        Returns:
            String output from the tool.
        """
        tool   = step.tool
        action = step.action
        params = step.params

        # ── File Manager ──────────────────────
        if tool == "file_manager":
            from tools.file_manager import FileManager
            fm = FileManager()
            result = await fm.execute(
                operation=action,
                path=params.get("path", ""),
                content=params.get("content", ""),
                destination=params.get("destination", ""),
            )
            return result.to_string()

        # ── Terminal ──────────────────────────
        if tool == "terminal":
            from tools.terminal import TerminalExecutor
            executor = TerminalExecutor()
            result = await executor.execute(params.get("command", action))
            return result.to_string()

        # ── App Launcher ──────────────────────
        if tool == "app_launcher":
            from tools.app_launcher import AppLauncher
            launcher = AppLauncher()
            result = await launcher.launch(params.get("app", action))
            return result.to_string()

        # ── Document Writer ───────────────────
        if tool == "document_writer":
            from tools.document_writer import DocumentWriter
            writer = DocumentWriter()
            result = await writer.create(
                content=params.get("content", ""),
                filename=params.get("filename", ""),
                fmt=params.get("format", "txt"),
            )
            return result.to_string()

        # ── System Monitor ────────────────────
        if tool == "system_monitor":
            from tools.system_monitor import SystemMonitor
            monitor = SystemMonitor()
            result = await monitor.get_status()
            return result.to_string()

        # ── Web Search ────────────────────────
        if tool == "web_search":
            from tools.web_search import WebSearch
            search = WebSearch()
            result = await search.search(params.get("query", ""))
            return result.to_string()

        raise ValueError(f"Unknown tool: '{tool}'")

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _dependencies_met(self, step: PlanStep, plan: Plan) -> bool:
        """Return True if all dependencies for a step are DONE."""
        for dep_index in step.depends_on:
            if dep_index < len(plan.steps):
                dep = plan.steps[dep_index]
                if dep.status != StepStatus.DONE:
                    return False
        return True

    def _requires_permission(self, step: PlanStep) -> bool:
        """Return True if the step needs user confirmation."""
        sensitive = {
            ("file_manager", "delete"),
            ("file_manager", "move"),
            ("terminal",     "run"),
        }
        return (step.tool, step.action) in sensitive

    async def _request_permission(self, step: PlanStep) -> bool:
        """
        Ask the user for permission to run a sensitive step.

        Falls back to PermissionManager if available,
        otherwise prompts via terminal.
        """
        if self._permission_manager:
            return await self._permission_manager.request(
                action=f"{step.tool}.{step.action}",
                details=str(step.params),
            )

        # Inline terminal prompt
        console.print(
            f"\n[bold yellow]⚠️  Permission required:[/bold yellow] "
            f"{step.tool}.{step.action} — {step.params}"
        )
        try:
            answer = input("Allow? [y/N] ").strip().lower()
            return answer in {"y", "yes"}
        except (EOFError, KeyboardInterrupt):
            return False


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

agent = AgentExecutor()
