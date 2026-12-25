"""Automatic Speech Recognition (ASR) module powered by faster-whisper."""

from __future__ import annotations

import io
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from app.config import settings
from app.lid.identifier import _resolve_language_name
from app.schemas import LanguageDetection, Transcript, VoiceSegment


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails at runtime."""


class BaseSpeechRecognizer(ABC):
    """Contract for multilingual and Tamil-English code-switched speech recognition."""

    @abstractmethod
    def transcribe(
        self,
        segment: VoiceSegment,
        language_hint: LanguageDetection | None = None,
    ) -> Transcript:
        """Transcribe a voice segment into text."""


class SpeechRecognizer(BaseSpeechRecognizer):
    """Lazy-loaded faster-whisper ASR supporting multilingual & code-switched speech."""

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.model_size = model_size or settings.whisper_model_size
        self.device = device or settings.whisper_device
        self.compute_type = compute_type or settings.whisper_compute_type
        self.cpu_threads = cpu_threads if cpu_threads is not None else settings.whisper_cpu_threads
        self._model_factory = model_factory
        self._model: Any = None
        self._model_lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model
            if self._model_factory is not None:
                self._model = self._model_factory()
                return self._model

            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise SpeechRecognitionError(
                    "faster-whisper is not installed. Install backend dependencies first."
                ) from exc

            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                )
            except Exception as exc:
                raise SpeechRecognitionError(
                    f"Failed to load Whisper ASR model '{self.model_size}': {exc}"
                ) from exc

            return self._model

    def transcribe(
        self,
        segment: VoiceSegment,
        language_hint: LanguageDetection | None = None,
    ) -> Transcript:
        """Transcribe a VoiceSegment, preserving automatic detection for code-switching."""
        if not segment.audio:
            raise ValueError("VoiceSegment audio is empty.")

        audio_bytes = segment.audio
        if not audio_bytes.startswith(b"RIFF"):
            audio_bytes = self._pcm_to_wav(audio_bytes, segment.sample_rate_hz)

        # Leave language=None when code-switched or no hint is given so Whisper can switch.
        forced_language: str | None = None
        if language_hint is not None and not language_hint.is_code_switched:
            forced_language = language_hint.primary_language

        model = self._get_model()
        try:
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language=forced_language,
                task="transcribe",
                vad_filter=False,
            )
            text = " ".join(
                seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
            ).strip()
        except Exception as exc:
            raise SpeechRecognitionError(f"ASR transcription failed: {exc}") from exc

        detected_code = getattr(info, "language", None) or (
            language_hint.primary_language if language_hint else "en"
        )
        raw_prob = getattr(info, "language_probability", None)
        confidence = (
            float(raw_prob)
            if raw_prob is not None
            else (language_hint.confidence if language_hint else None)
        )

        language = LanguageDetection(
            primary_language=detected_code,
            confidence=confidence,
            language_name=_resolve_language_name(detected_code),
            transcript=text,
            secondary_languages=language_hint.secondary_languages if language_hint else [],
            is_code_switched=language_hint.is_code_switched if language_hint else False,
        )
        return Transcript(text=text, language=language, is_final=True)

    @staticmethod
    def _pcm_to_wav(pcm_bytes: bytes, sample_rate_hz: int) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate_hz)
            wav_file.writeframes(pcm_bytes)
        return buffer.getvalue()
