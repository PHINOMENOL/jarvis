"""
Phase 11 regression tests — real PC status + voice command execution.

Covers the real-world voice failures:
  * system questions routed to TERMINAL with an empty command
  * "PC status" answered by the LLM instead of by a tool
  * "open download" not opening the Downloads directory
  * incomplete commands ("Open.") reaching the LLM, which invented a target
"""

import platform

import pytest

from core.intent_classifier import Intent, IntentClassifier, ClassificationResult
from core.tool_dispatcher import ToolDispatcher
from tools.path_opener import PathOpener
from tools.system_monitor import SystemMonitor, SystemStatus, format_system_status

classifier = IntentClassifier()
dispatcher = ToolDispatcher()


def classify(message: str) -> ClassificationResult:
    return classifier.classify(message)


# ──────────────────────────────────────────────
# A–E: system requests are classified as SYSTEM_STATUS
# ──────────────────────────────────────────────

@pytest.mark.parametrize("message, operation", [
    ("What is my PC status?", "full"),
    ("Hey, what is my PC status?", "full"),
    ("system status", "full"),
    ("system information", "full"),
    ("give me system information", "full"),
    ("full system status", "full"),
    ("Give me the full system status", "full"),
    ("Give me the pot of full system status", "full"),  # whisper noise
    ("computer status", "full"),
    ("check my PC", "full"),
    ("check my computer", "full"),
    ("how is my PC", "full"),
    ("how is my computer", "full"),
    ("Check my disk space", "disk"),
    ("check disk space", "disk"),
    ("check my disk", "disk"),
    ("how much disk space do I have", "disk"),
    ("how much free space is left", "disk"),
    ("how much RAM do I have", "memory"),
    ("check RAM", "memory"),
    ("check my RAM", "memory"),
    ("check memory usage", "memory"),
    ("CPU usage", "cpu"),
    ("check CPU", "cpu"),
    ("check cpu usage", "cpu"),
])
def test_system_requests_classify_as_system_status(message, operation):
    result = classify(message)
    assert result.intent is Intent.SYSTEM_STATUS, f"{message!r} → {result.intent}"
    assert result.params["operation"] == operation


@pytest.mark.parametrize("message", [
    "Check my disk space",
    "What is my PC status?",
    "check my RAM",
    "check CPU usage",
])
def test_system_requests_never_become_terminal(message):
    assert classify(message).intent is not Intent.TERMINAL


def test_system_status_requires_no_terminal_command():
    params = classify("Check my disk space").params
    assert "command" not in params
    assert params["operation"] == "disk"


# ──────────────────────────────────────────────
# I: conversation is not mistaken for a shell command
# ──────────────────────────────────────────────

@pytest.mark.parametrize("message", [
    "I need to know the systems that does.",
    "Tell me a joke about robots",
    "What is a CPU made of",
    "explain how memory works in a computer",
    "who is Tony Stark",
])
def test_conversation_is_not_terminal(message):
    assert classify(message).intent is not Intent.TERMINAL


@pytest.mark.parametrize("message", [
    "What is a CPU made of",
    "explain how memory works in a computer",
])
def test_explanatory_questions_are_not_system_status(message):
    assert classify(message).intent is not Intent.SYSTEM_STATUS


def test_real_shell_commands_still_reach_the_terminal():
    result = classify("ls -la /tmp")
    assert result.intent is Intent.TERMINAL
    assert result.params["command"] == "ls -la /tmp"


# ──────────────────────────────────────────────
# F–G: opening user directories
# ──────────────────────────────────────────────

def test_open_download_targets_downloads_directory():
    result = classify("open download")
    assert result.intent is Intent.OPEN_PATH
    assert result.params == {"directory": "downloads", "target": ""}


def test_open_downloads_plural():
    result = classify("Hey, open downloads")
    assert result.intent is Intent.OPEN_PATH
    assert result.params["directory"] == "downloads"


def test_download_is_never_a_terminal_command():
    assert classify("open download").intent is not Intent.TERMINAL


@pytest.mark.parametrize("message", [
    "can you open my downloads",
    "could you open downloads",
    "when you get a chance open downloads",
    "hey jarvis please open the downloads folder",
])
def test_polite_phrasings_open_the_folder_without_a_file_target(message):
    result = classify(message)
    assert result.intent is Intent.OPEN_PATH
    assert result.params["directory"] == "downloads"
    assert result.params["target"] == ""


def test_folder_named_after_the_target_still_resolves():
    result = classify("open my report in downloads")
    assert result.params["directory"] == "downloads"
    assert result.params["target"] == "report"


def test_open_download_document_extracts_target():
    result = classify("open download document")
    assert result.intent is Intent.OPEN_PATH
    assert result.params["directory"] == "downloads"
    assert result.params["target"] == "document"


@pytest.mark.asyncio
async def test_ambiguous_download_target_asks_instead_of_guessing(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "report document.pdf").touch()
    (downloads / "budget document.docx").touch()

    result = await PathOpener(home=tmp_path).open_directory("downloads", target="document")

    assert result.success is False
    assert result.clarification
    assert "report document.pdf" in result.clarification


def test_downloads_path_resolves_inside_home(tmp_path):
    (tmp_path / "Downloads").mkdir()
    opener = PathOpener(home=tmp_path)
    resolved = opener.resolve_directory("downloads")
    assert resolved == (tmp_path / "Downloads")


def test_unknown_directory_is_rejected(tmp_path):
    assert PathOpener(home=tmp_path).resolve_directory("../../etc") is None


@pytest.mark.asyncio
async def test_ambiguous_file_target_asks_instead_of_guessing(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "report notes.txt").touch()
    (downloads / "report final.txt").touch()

    result = await PathOpener(home=tmp_path).open_directory("downloads", "report")

    assert not result.success
    assert "report notes.txt" in result.clarification
    assert "report final.txt" in result.clarification


@pytest.mark.asyncio
async def test_missing_file_target_asks_instead_of_guessing(tmp_path):
    (tmp_path / "Downloads").mkdir()

    result = await PathOpener(home=tmp_path).open_directory("downloads", "invoice")

    assert not result.success
    assert "invoice" in result.clarification


@pytest.mark.asyncio
async def test_missing_directory_fails_without_claiming_success(tmp_path):
    result = await PathOpener(home=tmp_path).open_directory("downloads")
    assert not result.success
    assert "does not exist" in result.error


# ──────────────────────────────────────────────
# H: incomplete commands ask, never hallucinate
# ──────────────────────────────────────────────

@pytest.mark.parametrize("message", ["Open.", "open", "Open the", "please open", "launch"])
def test_incomplete_action_asks_for_clarification(message):
    result = classify(message)
    assert result.intent is Intent.CLARIFY
    question = result.params["question"].lower()
    assert "what would you like me to" in question
    for hallucination in ("vscode", "chrome", "code", ".txt"):
        assert hallucination not in question


@pytest.mark.asyncio
async def test_clarification_is_returned_without_running_a_tool():
    result = await dispatcher.dispatch(classify("Open."))
    assert result.clarification == "What would you like me to open?"
    assert result.tool_output == ""
    assert result.to_prompt_fragment() is None


@pytest.mark.asyncio
async def test_terminal_without_a_command_asks_instead_of_failing():
    result = await dispatcher.dispatch(classify("run a command"))
    assert result.clarification
    assert "command" in result.clarification.lower()


# ──────────────────────────────────────────────
# J–L: the dispatcher executes the tool and reports honestly
# ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_dispatcher_executes_system_status():
    result = await dispatcher.dispatch(classify("What is my PC status?"))

    assert result.intent is Intent.SYSTEM_STATUS
    assert result.success
    assert not result.skipped
    assert platform.node() in result.tool_output


@pytest.mark.asyncio
@pytest.mark.parametrize("message, marker", [
    ("Check my disk space", "Disk"),
    ("check my RAM", "RAM"),
    ("check CPU usage", "CPU"),
])
async def test_dispatcher_returns_the_requested_reading(message, marker):
    result = await dispatcher.dispatch(classify(message))
    assert result.success
    assert marker in result.tool_output


@pytest.mark.asyncio
async def test_failed_collection_is_not_reported_as_success(monkeypatch):
    async def failing_status(self) -> SystemStatus:
        return SystemStatus(success=False, error="psutil not installed")

    monkeypatch.setattr(SystemMonitor, "get_status", failing_status)

    result = await dispatcher.dispatch(classify("What is my PC status?"))

    assert result.success is False
    assert "psutil not installed" in result.error
    assert result.tool_output == ""
    assert "[Tool Error]" in result.to_prompt_fragment()


# ──────────────────────────────────────────────
# K: the tool reports real machine data
# ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_system_monitor_returns_real_machine_data():
    status = await SystemMonitor().get_status()

    assert status.success
    assert status.hostname == platform.node()
    assert status.os_info.startswith(platform.system())
    assert status.ram_total_gb > 0
    assert status.disk_total_gb > 0
    assert status.cpu_cores > 0
    assert status.uptime_seconds > 0


def test_report_contains_only_collected_values():
    status = SystemStatus(
        hostname="TEST-HOST",
        os_info="Linux 6.8.0",
        disk_total_gb=1000.0,
        disk_used_gb=180.0,
        disk_percent=18.0,
    )
    report = format_system_status(status, "disk")

    assert "TEST-HOST" in report
    assert "180.0 GB used" in report
    assert "820.0 GB free" in report


# ──────────────────────────────────────────────
# M–N: existing behaviour is unchanged
# ──────────────────────────────────────────────

def test_chrome_launch_still_classified_as_app():
    result = classify("open chrome")
    assert result.intent is Intent.LAUNCH_APP
    assert result.params["app"] == "chrome"


def test_vscode_launch_still_classified_as_app():
    assert classify("launch vs code").intent is Intent.LAUNCH_APP


@pytest.mark.parametrize("message, operation", [
    ("read the file notes.txt", "read"),
    ("delete the file old.log", "delete"),
])
def test_filesystem_operations_still_classified(message, operation):
    result = classify(message)
    assert result.intent is Intent.FILESYSTEM
    assert result.params["operation"] == operation


def test_greetings_remain_chat():
    assert classify("hello there").intent is Intent.CHAT
