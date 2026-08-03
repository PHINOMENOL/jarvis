"""
app.py — JARVIS entry point.

Bootstraps the application: validates config, initialises core
components, and hands control to the CLI conversation loop.

Usage:
    python app.py
    python app.py --debug
    python app.py --provider ollama --model phi3:mini
"""

import asyncio
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# ── Internal imports ──────────────────────────────────────────
from config import LLMProvider, settings
from core.logger import get_logger
from core.assistant import Assistant
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech
from voice.wake_word import WakeWordDetector

console = Console()
logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Banner
# ──────────────────────────────────────────────────────────────

def _print_banner() -> None:
    """Print the JARVIS startup banner."""
    title = Text("J.A.R.V.I.S", style="bold cyan", justify="center")
    subtitle = Text(
        "Just A Rather Very Intelligent System",
        style="dim white",
        justify="center",
    )
    provider_line = Text(
        f"Provider: {settings.llm_provider.value.upper()}  |  "
        f"Model: {settings.get_active_model()}  |  "
        f"User: {settings.user_name}",
        style="bold green",
        justify="center",
    )

    banner = Text.assemble(title, "\n", subtitle, "\n\n", provider_line)
    console.print(Panel(banner, border_style="cyan", padding=(1, 4)))
    console.print(
        "  Type [bold yellow]'exit'[/] or [bold yellow]'quit'[/] to shut down.  "
        "Type [bold yellow]'clear'[/] to reset memory.\n",
        justify="center",
    )


# ──────────────────────────────────────────────────────────────
# Conversation loop
# ──────────────────────────────────────────────────────────────

async def _run_loop(assistant: Assistant) -> None:
    """
    Main async conversation loop.

    Reads user input, sends it to the assistant, and prints
    the response. Handles special commands (exit, clear).
    """
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory

    session: PromptSession = PromptSession(
        history=FileHistory(str(settings.cli_history_file)),
        auto_suggest=AutoSuggestFromHistory(),
    )

    while True:
        try:
            # ── Get user input ─────────────────────────────
            raw = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: session.prompt(
                    f"\n[{settings.user_name}] → "
                ),
            )
            user_input = raw.strip()

            if not user_input:
                continue

            # ── Built-in commands ──────────────────────────
            if user_input.lower() in {"exit", "quit", "bye"}:
                console.print(
                    f"\n[cyan]{settings.assistant_name}:[/] Shutting down. Goodbye, {settings.user_name}.\n"
                )
                break

            if user_input.lower() == "clear":
                assistant.clear_memory()
                console.print(f"[dim]Memory cleared.[/]\n")
                continue

            if user_input.lower() == "status":
                _print_status(assistant)
                continue

            # ── Process message ────────────────────────────
            console.print(f"\n[cyan bold]{settings.assistant_name}:[/] ", end="")

            response = await assistant.chat(user_input)

            # If streaming is off, print full response at once
            if not settings.stream_responses:
                console.print(response)

            console.print()  # Newline after response

        except KeyboardInterrupt:
            console.print(
                f"\n\n[cyan]{settings.assistant_name}:[/] Interrupted. Type 'exit' to quit.\n"
            )
            continue

        except EOFError:
            # Ctrl+D
            console.print(f"\n[cyan]{settings.assistant_name}:[/] Goodbye, {settings.user_name}.\n")
            break

        except Exception as e:
            logger.error(f"Unhandled error in conversation loop: {e}")
            console.print(f"[red]Error:[/] {e}")


def _print_status(assistant: Assistant) -> None:
    """Print current JARVIS runtime status."""
    from rich.table import Table

    table = Table(title="JARVIS Status", border_style="cyan", show_header=False)
    table.add_column("Key", style="bold white")
    table.add_column("Value", style="green")

    table.add_row("Provider", settings.llm_provider.value)
    table.add_row("Model", settings.get_active_model())
    table.add_row("Memory turns", str(len(assistant.get_history())))
    table.add_row("Max turns", str(settings.memory_max_turns))
    table.add_row("Log level", settings.log_level.value)
    table.add_row("Streaming", str(settings.stream_responses))

    console.print(table)


# ──────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────



async def _run_voice_loop(assistant) -> None:
    stt      = SpeechToText(model_size="tiny")
    tts      = TextToSpeech(rate=175)
    detector = WakeWordDetector()
    console.print(Panel(
        "[bold cyan]Voice Mode Active[/bold cyan]\n"
        "Say [bold yellow]'NOVA'[/bold yellow] to start speaking.",
        border_style="cyan",
    ))
    async def on_wake(wake_result):
        console.print(f"\n[cyan]Wake word:[/cyan] '{wake_result.wake_word}' — listening...")
        await tts.speak("Yes?")
        transcription = await stt.listen(max_seconds=15)
        if not transcription.success or not transcription.text.strip():
            await tts.speak("Sorry, I didn't catch that.")
            return
        user_input = transcription.text.strip()
        console.print(f"\n[bold]{settings.user_name}:[/bold] {user_input}")
        console.print(f"\n[cyan bold]{settings.assistant_name}:[/cyan bold] ", end="")
        response = await assistant.chat(user_input)
        console.print()
        await tts.speak(response)
    try:
        await detector.start(callback=on_wake)
    except KeyboardInterrupt:
        detector.stop()
        console.print(f"\n[cyan]{settings.assistant_name}:[/cyan] Voice mode stopped.")


@click.command()
@click.option(
    "--provider",
    type=click.Choice([p.value for p in LLMProvider]),
    default=None,
    help="Override the LLM provider from .env.",
)
@click.option(
    "--model",
    default=None,
    help="Override the model name from .env.",
)
@click.option(
    "--voice",
    is_flag=True,
    default=False,
    help="Enable voice mode (STT + TTS + wake word).",
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable DEBUG log level.",
)
def main(provider: str | None, model: str | None, debug: bool, voice: bool = False) -> None:
    """Start the JARVIS AI assistant."""

    # ── Apply CLI overrides ────────────────────────────────
    if provider:
        settings.llm_provider = LLMProvider(provider)
    if model:
        # Dynamically set the correct model field
        field = f"{settings.llm_provider.value}_model"
        setattr(settings, field, model)
    if debug:
        settings.log_level = "DEBUG"  # type: ignore[assignment]

    # ── Bootstrap ─────────────────────────────────────────
    settings.ensure_directories()

    # Re-init logger now that log level might have changed
    from core.logger import setup_logging
    setup_logging()

    logger.info(
        f"Starting JARVIS | provider={settings.llm_provider.value} "
        f"model={settings.get_active_model()}"
    )

    # ── Validate provider config ───────────────────────────
    ready, reason = settings.validate_provider_ready()
    if not ready:
        console.print(f"[bold red]Configuration error:[/] {reason}")
        sys.exit(1)

    # ── Initialise assistant ───────────────────────────────
    try:
        assistant = Assistant()
    except Exception as e:
        logger.critical(f"Failed to initialise assistant: {e}")
        console.print(f"[bold red]Startup failed:[/] {e}")
        sys.exit(1)

    # ── Print banner & run ─────────────────────────────────
    _print_banner()

    if voice:
        try:
            asyncio.run(_run_voice_loop(assistant))
        except Exception as e:
            logger.critical(f"Voice mode error: {e}")
            console.print(f"[bold red]Voice error:[/bold red] {e}")
            sys.exit(1)
        return

    try:
        asyncio.run(_run_loop(assistant))
    except Exception as e:
        logger.critical(f"Fatal error: {e}")
        console.print(f"[bold red]Fatal error:[/] {e}")
        sys.exit(1)
    finally:
        logger.info("JARVIS shut down.")


if __name__ == "__main__":
    main()


async def _run_voice_loop(assistant) -> None:
    stt      = SpeechToText(model_size="tiny")
    tts      = TextToSpeech(rate=175)
    detector = WakeWordDetector()

    console.print(Panel(
        "[bold cyan]Voice Mode Active[/bold cyan]\n"
        "Say [bold yellow]'NOVA'[/bold yellow] to start speaking.",
        border_style="cyan",
    ))

    async def on_wake(wake_result):
        console.print(f"\n[cyan]Wake word:[/cyan] '{wake_result.wake_word}' — listening...")
        await tts.speak("Yes?")
        transcription = await stt.listen(max_seconds=15)
        if not transcription.success or not transcription.text.strip():
            await tts.speak("Sorry, I didn't catch that.")
            return
        user_input = transcription.text.strip()
        console.print(f"\n[bold]{settings.user_name}:[/bold] {user_input}")
        console.print(f"\n[cyan bold]{settings.assistant_name}:[/cyan bold] ", end="")
        response = await assistant.chat(user_input)
        console.print()
        await tts.speak(response)

    try:
        await detector.start(callback=on_wake)
    except KeyboardInterrupt:
        detector.stop()
        console.print(f"\n[cyan]{settings.assistant_name}:[/cyan] Voice mode stopped.")
