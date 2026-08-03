"""
voice/speech_to_text.py — Speech-to-text for JARVIS.

Records audio from the microphone and transcribes it to text
using faster-whisper (offline, no API key needed).

Models (downloaded automatically on first use):
    tiny    — fastest, least accurate (~39MB)
    base    — good balance (~74MB)
    small   — better accuracy (~244MB)  ← recommended for i5/6GB
    medium  — high accuracy (~769MB)
    large   — best accuracy (~1.5GB)

Requirements:
    pip install faster-whisper sounddevice numpy

Hardware:
    Works on CPU. GPU optional but not required.
"""

import asyncio
import io
import time
from dataclasses import dataclass
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEFAULT_MODEL       = "small"
DEFAULT_LANGUAGE    = "en"          # Set to None for auto-detect
DEFAULT_SAMPLE_RATE = 16000         # Hz — Whisper expects 16kHz
DEFAULT_CHANNELS    = 1             # Mono
MAX_RECORD_SECONDS  = 30            # Safety cap
SILENCE_THRESHOLD   = 0.005         # RMS below this = silence
SILENCE_DURATION    = 1.5           # Seconds of silence before stopping


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class TranscriptionResult:
    """
    Result from a speech-to-text transcription.

    Attributes:
        text:       The transcribed text.
        language:   Detected or forced language code.
        confidence: Average log probability (higher = more confident).
        duration:   Audio duration in seconds.
        success:    Whether transcription succeeded.
        error:      Error message if failed.
    """
    text:       str   = ""
    language:   str   = ""
    confidence: float = 0.0
    duration:   float = 0.0
    success:    bool  = True
    error:      str   = ""

    def __str__(self) -> str:
        if not self.success:
            return f"STT Error: {self.error}"
        return self.text


# ──────────────────────────────────────────────
# Speech to Text
# ──────────────────────────────────────────────

class SpeechToText:
    """
    Offline speech recognition using faster-whisper.

    Supports both push-to-talk (record for fixed duration) and
    voice-activated recording (auto-stops on silence).
    """

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        language: str | None = DEFAULT_LANGUAGE,
        device: str = "cpu",
        compute_type: str = "int8",   # int8 = fastest on CPU
    ) -> None:
        self.model_size   = model_size
        self.language     = language
        self.device       = device
        self.compute_type = compute_type
        self._model       = None      # Lazy load on first use
        logger.info(
            f"SpeechToText ready | model={model_size} "
            f"language={language} device={device}"
        )

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def listen(self, max_seconds: float = MAX_RECORD_SECONDS) -> TranscriptionResult:
        """
        Record from microphone until silence, then transcribe.

        Uses voice-activity detection to automatically stop
        recording when the user stops speaking.

        Args:
            max_seconds: Maximum recording duration (safety cap).

        Returns:
            TranscriptionResult with transcribed text.
        """
        try:
            audio_data = await asyncio.get_event_loop().run_in_executor(
                None, self._record_until_silence, max_seconds
            )
            return await self._transcribe(audio_data)
        except Exception as e:
            logger.error(f"STT listen error: {e}")
            return TranscriptionResult(success=False, error=str(e))

    async def transcribe_file(self, path: Path) -> TranscriptionResult:
        """
        Transcribe an existing audio file.

        Args:
            path: Path to the audio file (wav, mp3, m4a, etc.)

        Returns:
            TranscriptionResult with transcribed text.
        """
        if not path.exists():
            return TranscriptionResult(
                success=False, error=f"File not found: {path}"
            )
        try:
            return await asyncio.get_event_loop().run_in_executor(
                None, self._transcribe_sync, str(path)
            )
        except Exception as e:
            logger.error(f"STT file transcription error: {e}")
            return TranscriptionResult(success=False, error=str(e))

    # ──────────────────────────────────────────
    # Recording
    # ──────────────────────────────────────────

    def _record_until_silence(self, max_seconds: float) -> bytes:
        """
        Record audio from the default microphone.

        Stops automatically when SILENCE_DURATION seconds of silence
        is detected, or when max_seconds is reached.

        Returns:
            Raw WAV audio bytes.
        """
        try:
            import sounddevice as sd
            import numpy as np
        except ImportError:
            raise RuntimeError(
                "sounddevice and numpy are required for voice input. "
                "Run: pip install sounddevice numpy"
            )

        logger.info("Recording... (speak now)")
        chunks: list = []
        silent_chunks = 0
        chunk_size = int(DEFAULT_SAMPLE_RATE * 0.1)   # 100ms chunks
        max_chunks = int(max_seconds / 0.1)
        silence_chunks_needed = int(SILENCE_DURATION / 0.1)

        with sd.InputStream(
            samplerate=DEFAULT_SAMPLE_RATE,
            channels=DEFAULT_CHANNELS,
            dtype="float32",
        ) as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_size)
                chunks.append(chunk)

                # Voice activity detection — RMS energy
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                if rms < SILENCE_THRESHOLD:
                    silent_chunks += 1
                    if silent_chunks >= silence_chunks_needed and len(chunks) > 10:
                        logger.debug("Silence detected — stopping recording.")
                        break
                else:
                    silent_chunks = 0

        import numpy as np
        audio = np.concatenate(chunks, axis=0)
        duration = len(audio) / DEFAULT_SAMPLE_RATE
        logger.info(f"Recorded {duration:.1f}s of audio")

        # Convert to WAV bytes
        return self._numpy_to_wav(audio)

    def _numpy_to_wav(self, audio) -> bytes:
        """Convert a numpy float32 array to WAV bytes."""
        import numpy as np
        import wave

        # Convert float32 → int16
        audio_int16 = (audio * 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(DEFAULT_CHANNELS)
            wf.setsampwidth(2)   # int16 = 2 bytes
            wf.setframerate(DEFAULT_SAMPLE_RATE)
            wf.writeframes(audio_int16.tobytes())
        return buf.getvalue()

    # ──────────────────────────────────────────
    # Transcription
    # ──────────────────────────────────────────

    async def _transcribe(self, wav_bytes: bytes) -> TranscriptionResult:
        """Transcribe WAV bytes using faster-whisper."""
        return await asyncio.get_event_loop().run_in_executor(
            None, self._transcribe_bytes, wav_bytes
        )

    def _transcribe_bytes(self, wav_bytes: bytes) -> TranscriptionResult:
        """Sync transcription from WAV bytes (runs in executor)."""
        model = self._load_model()
        buf = io.BytesIO(wav_bytes)

        segments, info = model.transcribe(
            buf,
            language=self.language,
            beam_size=5,
            vad_filter=True,           # Filter non-speech regions
            vad_parameters={"min_silence_duration_ms": 500},
        )

        texts: list[str] = []
        confidences: list[float] = []

        for segment in segments:
            texts.append(segment.text.strip())
            confidences.append(segment.avg_logprob)

        full_text = " ".join(texts).strip()
        avg_conf  = sum(confidences) / len(confidences) if confidences else 0.0

        logger.info(f"Transcribed: {full_text!r} (conf={avg_conf:.2f})")

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            confidence=avg_conf,
            duration=info.duration,
            success=bool(full_text),
            error="" if full_text else "No speech detected.",
        )

    def _transcribe_sync(self, file_path: str) -> TranscriptionResult:
        """Sync transcription from a file path (runs in executor)."""
        model = self._load_model()
        segments, info = model.transcribe(
            file_path,
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        texts = [s.text.strip() for s in segments]
        full_text = " ".join(texts).strip()
        return TranscriptionResult(
            text=full_text,
            language=info.language,
            success=bool(full_text),
            error="" if full_text else "No speech detected.",
        )

    def _load_model(self):
        """Lazy-load the Whisper model on first use."""
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError(
                "faster-whisper is not installed. "
                "Run: pip install faster-whisper"
            )

        logger.info(f"Loading Whisper model '{self.model_size}'... (first run may take a moment)")
        start = time.time()
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        logger.info(f"Whisper model loaded in {time.time() - start:.1f}s")
        return self._model
