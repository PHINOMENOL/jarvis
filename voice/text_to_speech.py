"""
voice/text_to_speech.py — Text-to-speech for JARVIS.

Converts text responses to spoken audio using pyttsx3 (offline).
Supports voice selection, speed, and volume control.

Requirements:
    pip install pyttsx3
    sudo apt install espeak espeak-ng   # Linux voice engine

Optional (better voices):
    pip install TTS   # Coqui TTS — higher quality but heavier
"""

import asyncio
import threading
from dataclasses import dataclass

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_RATE   = 175    # Words per minute (normal = 175, fast = 220)
DEFAULT_VOLUME = 0.9    # 0.0 → 1.0
DEFAULT_VOICE  = None   # None = system default; set to voice ID to override


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class SpeechResult:
    """
    Result from a text-to-speech operation.

    Attributes:
        success: Whether speech was produced.
        text:    The text that was spoken.
        error:   Error message if failed.
    """
    success: bool
    text:    str = ""
    error:   str = ""

    def to_string(self) -> str:
        if not self.success:
            return f"TTS Error: {self.error}"
        return f"Spoke: {self.text[:60]}..."


# ──────────────────────────────────────────────
# Text to Speech
# ──────────────────────────────────────────────

class TextToSpeech:
    """
    Offline text-to-speech using pyttsx3.

    Runs speech synthesis in a background thread to avoid
    blocking the async event loop.
    """

    def __init__(
        self,
        rate: int = DEFAULT_RATE,
        volume: float = DEFAULT_VOLUME,
        voice_id: str | None = DEFAULT_VOICE,
    ) -> None:
        self.rate     = rate
        self.volume   = volume
        self.voice_id = voice_id
        self._engine  = None     # Lazy init
        self._lock    = threading.Lock()
        logger.info(f"TextToSpeech ready | rate={rate} volume={volume}")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def speak(self, text: str) -> SpeechResult:
        """
        Speak text aloud using the system TTS engine.

        Runs in a thread executor to keep the async loop unblocked.

        Args:
            text: The text to speak.

        Returns:
            SpeechResult indicating success or failure.
        """
        if not text or not text.strip():
            return SpeechResult(success=False, error="Empty text provided.")

        # Clean text before speaking
        clean = self._clean_text(text)
        logger.info(f"TTS speaking: {clean[:80]!r}")

        try:
            await asyncio.get_event_loop().run_in_executor(
                None, self._speak_sync, clean
            )
            return SpeechResult(success=True, text=clean)
        except Exception as e:
            logger.error(f"TTS error: {e}")
            return SpeechResult(success=False, text=text, error=str(e))

    async def speak_async(self, text: str) -> None:
        """
        Fire-and-forget version of speak().

        Starts speaking without waiting for completion.
        Useful for non-blocking announcements.
        """
        asyncio.get_event_loop().run_in_executor(
            None, self._speak_sync, self._clean_text(text)
        )

    def stop(self) -> None:
        """Stop any currently playing speech immediately."""
        if self._engine:
            try:
                self._engine.stop()
                logger.debug("TTS stopped.")
            except Exception as e:
                logger.warning(f"TTS stop error: {e}")

    def list_voices(self) -> list[dict]:
        """
        Return all available TTS voices on this system.

        Returns:
            List of {"id": ..., "name": ..., "lang": ...} dicts.
        """
        engine = self._get_engine()
        voices = engine.getProperty("voices")
        return [
            {
                "id":   v.id,
                "name": v.name,
                "lang": v.languages[0] if v.languages else "unknown",
            }
            for v in (voices or [])
        ]

    def set_rate(self, rate: int) -> None:
        """Change speaking rate (words per minute)."""
        self.rate = rate
        if self._engine:
            self._engine.setProperty("rate", rate)
        logger.info(f"TTS rate set to {rate} wpm")

    def set_volume(self, volume: float) -> None:
        """Change volume (0.0 to 1.0)."""
        self.volume = max(0.0, min(1.0, volume))
        if self._engine:
            self._engine.setProperty("volume", self.volume)
        logger.info(f"TTS volume set to {self.volume}")

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _speak_sync(self, text: str) -> None:
        """
        Synchronous speech (runs in thread executor).

        pyttsx3 is not thread-safe, so a lock ensures
        only one utterance plays at a time.
        """
        with self._lock:
            engine = self._get_engine()
            engine.say(text)
            engine.runAndWait()

    def _get_engine(self):
        """Lazy-initialise the pyttsx3 engine."""
        if self._engine is not None:
            return self._engine

        try:
            import pyttsx3
        except ImportError:
            raise RuntimeError(
                "pyttsx3 is not installed. Run: pip install pyttsx3\n"
                "Also install espeak: sudo apt install espeak espeak-ng"
            )

        engine = pyttsx3.init()
        engine.setProperty("rate",   self.rate)
        engine.setProperty("volume", self.volume)

        # Set specific voice if configured
        if self.voice_id:
            engine.setProperty("voice", self.voice_id)

        self._engine = engine
        logger.info("pyttsx3 engine initialised.")
        return self._engine

    def _clean_text(self, text: str) -> str:
        """
        Remove characters that cause TTS to misbehave.

        Strips markdown formatting, code blocks, and special symbols
        so JARVIS speaks naturally instead of reading raw markup.
        """
        import re

        # Remove markdown code blocks
        text = re.sub(r"```[\s\S]*?```", "code block omitted", text)
        text = re.sub(r"`[^`]+`", "", text)

        # Remove markdown formatting
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)   # bold
        text = re.sub(r"\*(.+?)\*",     r"\1", text)   # italic
        text = re.sub(r"#+\s*",         "",    text)   # headers
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # links

        # Remove excessive whitespace
        text = re.sub(r"\n{2,}", ". ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()
