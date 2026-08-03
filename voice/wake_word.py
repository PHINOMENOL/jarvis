"""
voice/wake_word.py — Wake word detection for JARVIS.

Listens continuously for a trigger phrase ("hey jarvis", "jarvis", etc.)
using a lightweight keyword matching approach on Whisper transcriptions.

Two modes:
    1. Whisper-based (default) — transcribes short audio chunks and
       checks for the wake word. No extra model needed.
    2. Placeholder for pvporcupine — a dedicated wake word engine
       (lower CPU, always-on) for Phase 4.

Requirements:
    pip install faster-whisper sounddevice numpy
"""

import asyncio
import time
from dataclasses import dataclass

from core.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_WAKE_WORDS = ["hey nova", "nova", "hey computer", "computer", "hello nova"]
CHUNK_DURATION     = 2.0    # Seconds of audio per detection check
COOLDOWN_SECONDS   = 1.5    # Wait after detection before listening again


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class WakeWordResult:
    """
    Result from a wake word detection cycle.

    Attributes:
        detected:   Whether a wake word was found.
        wake_word:  Which wake word was matched.
        transcript: Full transcription of the audio chunk.
        confidence: STT confidence score.
    """
    detected:   bool  = False
    wake_word:  str   = ""
    transcript: str   = ""
    confidence: float = 0.0


# ──────────────────────────────────────────────
# Wake Word Detector
# ──────────────────────────────────────────────

class WakeWordDetector:
    """
    Continuously monitors audio for a wake word.

    Uses faster-whisper to transcribe short audio chunks and
    checks each transcription for configured wake word phrases.

    Usage:
        detector = WakeWordDetector()
        await detector.start(callback=on_wake)

        async def on_wake(result: WakeWordResult):
            print(f"Wake word detected: {result.wake_word}")
    """

    def __init__(
        self,
        wake_words: list[str] | None = None,
        model_size: str = "tiny",      # Tiny is fast enough for detection
        language: str = "en",
    ) -> None:
        self.wake_words  = [w.lower() for w in (wake_words or DEFAULT_WAKE_WORDS)]
        self.model_size  = model_size
        self.language    = language
        self._running    = False
        self._stt        = None     # Lazy init
        logger.info(f"WakeWordDetector ready | words={self.wake_words}")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def start(self, callback) -> None:
        """
        Start continuous wake word detection.

        Runs until stop() is called. For each audio chunk where
        a wake word is detected, `callback` is awaited.

        Args:
            callback: Async function called with WakeWordResult on detection.
        """
        self._running = True
        logger.info("Wake word detection started.")

        while self._running:
            try:
                result = await self._check_chunk()

                if result.detected:
                    logger.info(f"Wake word detected: '{result.wake_word}'")
                    await callback(result)
                    await asyncio.sleep(COOLDOWN_SECONDS)

            except Exception as e:
                logger.error(f"Wake word detection error: {e}")
                await asyncio.sleep(1.0)

    def stop(self) -> None:
        """Stop the detection loop."""
        self._running = False
        logger.info("Wake word detection stopped.")

    async def check_once(self) -> WakeWordResult:
        """
        Record a single chunk and check for wake word.

        Useful for testing without running the full loop.

        Returns:
            WakeWordResult with detection status.
        """
        return await self._check_chunk()

    # ──────────────────────────────────────────
    # Detection logic
    # ──────────────────────────────────────────

    async def _check_chunk(self) -> WakeWordResult:
        """
        Record a short audio chunk and check for wake word.

        Returns:
            WakeWordResult indicating detection status.
        """
        stt = self._get_stt()

        # Record a short chunk
        try:
            audio_bytes = await asyncio.get_event_loop().run_in_executor(
                None, self._record_chunk
            )
        except Exception as e:
            logger.debug(f"Chunk record error: {e}")
            return WakeWordResult(detected=False)

        # Transcribe the chunk
        result = await stt.transcribe_file_bytes(audio_bytes)

        if not result.success or not result.text:
            return WakeWordResult(detected=False, transcript=result.text)

        transcript_lower = result.text.lower()
        logger.debug(f"Wake check transcript: {transcript_lower!r}")

        # Check for any wake word in the transcription
        for wake_word in self.wake_words:
            if wake_word in transcript_lower:
                return WakeWordResult(
                    detected=True,
                    wake_word=wake_word,
                    transcript=result.text,
                    confidence=result.confidence,
                )

        return WakeWordResult(detected=False, transcript=result.text)

    def _record_chunk(self) -> bytes:
        """
        Record a fixed-duration audio chunk from the microphone.

        Returns:
            WAV bytes of the recorded chunk.
        """
        try:
            import sounddevice as sd
            import numpy as np
            import io
            import wave
        except ImportError:
            raise RuntimeError(
                "sounddevice and numpy required. "
                "Run: pip install sounddevice numpy"
            )

        sample_rate = 16000
        samples = int(sample_rate * CHUNK_DURATION)

        audio = sd.rec(
            samples,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        # Convert to WAV bytes
        audio_int16 = (audio * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        return buf.getvalue()

    def _get_stt(self):
        """Lazy-init the STT engine used for wake word detection."""
        if self._stt is not None:
            return self._stt

        from voice.speech_to_text import SpeechToText
        self._stt = SpeechToText(
            model_size=self.model_size,
            language=self.language,
        )

        # Monkey-patch a bytes transcription method
        import io as _io

        async def transcribe_file_bytes(wav_bytes: bytes):
            return await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._stt._transcribe_bytes(wav_bytes)
            )

        self._stt.transcribe_file_bytes = transcribe_file_bytes
        return self._stt
