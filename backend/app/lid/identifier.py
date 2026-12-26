"""Spoken Language Identification (LID) module powered by faster-whisper."""

from __future__ import annotations

import io
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from app.config import settings
from app.schemas import LanguageDetection, VoiceSegment

# Standard ISO 639-1 language names supported by multilingual Whisper models.
WHISPER_LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "ba": "Bashkir",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "bo": "Tibetan",
    "br": "Breton",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fo": "Faroese",
    "fr": "French",
    "gl": "Galician",
    "gu": "Gujarati",
    "ha": "Hausa",
    "haw": "Hawaiian",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "ht": "Haitian Creole",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "jw": "Javanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "la": "Latin",
    "lb": "Luxembourgish",
    "ln": "Lingala",
    "lo": "Lao",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mg": "Malagasy",
    "mi": "Maori",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "mt": "Maltese",
    "my": "Myanmar",
    "ne": "Nepali",
    "nl": "Dutch",
    "nn": "Nynorsk",
    "no": "Norwegian",
    "oc": "Occitan",
    "pa": "Punjabi",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sa": "Sanskrit",
    "sd": "Sindhi",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sn": "Shona",
    "so": "Somali",
    "sq": "Albanian",
    "sr": "Serbian",
    "su": "Sundanese",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "tg": "Tajik",
    "th": "Thai",
    "tk": "Turkmen",
    "tl": "Tagalog",
    "tr": "Turkish",
    "tt": "Tatar",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "yi": "Yiddish",
    "yo": "Yoruba",
    "zh": "Chinese",
    "yue": "Cantonese",
}


class InvalidAudioError(ValueError):
    """Raised when uploaded or streamed audio is empty, corrupt, or unreadable."""


class LanguageDetectionError(RuntimeError):
    """Raised when language identification fails at runtime."""


class BaseLanguageIdentifier(ABC):
    """Contract for automatic spoken-language identification and dynamic switching."""

    @abstractmethod
    def identify(self, segment: VoiceSegment) -> LanguageDetection:
        """Identify the spoken language(s) in a voice segment without manual selection."""


def _resolve_language_name(language_code: str) -> str:
    """Return a human-readable language name for a Whisper ISO 639-1 code."""
    normalized = language_code.strip().lower()
    return WHISPER_LANGUAGE_NAMES.get(normalized, normalized)


_NAME_TO_CODE: dict[str, str] = {
    name.lower(): code for code, name in WHISPER_LANGUAGE_NAMES.items()
}


def _normalize_language_code(raw_language: str) -> str:
    """Convert either an ISO 639-1 code or full language name into an ISO code."""
    cleaned = raw_language.strip().lower()
    if cleaned in WHISPER_LANGUAGE_NAMES:
        return cleaned
    return _NAME_TO_CODE.get(cleaned, cleaned)


def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate_hz: int = 16000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes in a WAV container for decoding."""
    if len(pcm_bytes) % 2 != 0:
        raise InvalidAudioError("Raw PCM audio byte length must be a multiple of 2.")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


class LanguageIdentifier(BaseLanguageIdentifier):
    """Automatic spoken language identifier using faster-whisper with lazy loading."""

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
        self._thread_local = threading.local()

    def _get_model(self) -> Any:
        """Lazily load and cache the WhisperModel instance on first use."""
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
                raise LanguageDetectionError(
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
                raise LanguageDetectionError(
                    f"Failed to load Whisper model '{self.model_size}': {exc}"
                ) from exc

            return self._model

    def identify_audio_bytes(self, audio_bytes: bytes) -> LanguageDetection:
        """Identify spoken language and transcript from encoded audio bytes."""
        if not audio_bytes:
            raise InvalidAudioError("Audio payload is empty.")

        # Use Groq's cloud Whisper endpoint when configured (0 MB local RAM, ~0.3s latency).
        if (
            self._model_factory is None
            and "api.groq.com" in settings.translation_api_url
            and settings.translation_api_key
        ):
            return self._identify_via_groq(audio_bytes)

        model = self._get_model()

        try:
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language=None,
                task="transcribe",
                vad_filter=False,
            )
            transcript = " ".join(
                seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
            ).strip()
        except InvalidAudioError:
            raise
        except Exception as exc:
            message = str(exc).lower()
            if any(
                token in message
                for token in ("invalid data", "could not open", "decode", "format", "corrupt")
            ):
                raise InvalidAudioError(f"Invalid or unsupported audio format: {exc}") from exc
            raise LanguageDetectionError(f"Language identification failed: {exc}") from exc

        language_code = getattr(info, "language", None)
        if not language_code:
            raise LanguageDetectionError("Could not detect spoken language from the audio.")

        raw_prob = getattr(info, "language_probability", None)
        confidence = float(raw_prob) if raw_prob is not None else None

        return LanguageDetection(
            primary_language=language_code,
            confidence=confidence,
            language_name=_resolve_language_name(language_code),
            transcript=transcript,
        )

    def _identify_via_groq(self, audio_bytes: bytes) -> LanguageDetection:
        """Run automatic language ID and ASR via Groq Whisper with model fallback on 429."""
        import time

        import httpx

        models_to_try = ("whisper-large-v3", "whisper-large-v3-turbo")
        response: httpx.Response | None = None

        try:
            client = getattr(self._thread_local, "groq_client", None)
            if client is None:
                client = httpx.Client(timeout=20.0)
                self._thread_local.groq_client = client
            for idx, groq_model in enumerate(models_to_try):
                response = client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {settings.translation_api_key}"},
                    data={
                        "model": groq_model,
                        "response_format": "verbose_json",
                        "temperature": "0.0",
                    },
                    files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                )
                if response.status_code == 429:
                    if idx == 0:
                        # Switch immediately to whisper-large-v3-turbo's separate quota.
                        continue
                    wait_s = min(float(response.headers.get("retry-after", "2.0")), 4.0)
                    time.sleep(wait_s)
                    response = client.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {settings.translation_api_key}"},
                        data={
                            "model": groq_model,
                            "response_format": "verbose_json",
                            "temperature": "0.0",
                        },
                        files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                    )
                break
            assert response is not None
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise LanguageDetectionError(f"Groq Whisper request failed: {exc}") from exc

        raw_lang = (payload.get("language") or "").strip()
        if not raw_lang:
            raise LanguageDetectionError("Could not detect spoken language from the audio.")

        language_code = _normalize_language_code(raw_lang)

        # Filter out segments that Whisper flags as non-speech / background noise.
        segments = payload.get("segments") or []
        if segments and all(float(seg.get("no_speech_prob", 0.0)) > 0.6 for seg in segments):
            transcript = ""
        else:
            transcript = (payload.get("text") or "").strip()

        return LanguageDetection(
            primary_language=language_code,
            confidence=None,
            language_name=_resolve_language_name(language_code),
            transcript=transcript,
        )

    def identify(self, segment: VoiceSegment) -> LanguageDetection:
        """Identify spoken language from a VoiceSegment (WAV or raw 16-bit mono PCM)."""
        if not segment.audio:
            raise InvalidAudioError("VoiceSegment audio is empty.")

        audio_bytes = segment.audio
        if not audio_bytes.startswith(b"RIFF"):
            audio_bytes = _pcm_to_wav_bytes(audio_bytes, sample_rate_hz=segment.sample_rate_hz)

        return self.identify_audio_bytes(audio_bytes)


_default_identifier: LanguageIdentifier | None = None


def get_language_identifier() -> LanguageIdentifier:
    """Return the shared lazily-loaded LanguageIdentifier instance."""
    global _default_identifier
    if _default_identifier is None:
        _default_identifier = LanguageIdentifier()
    return _default_identifier
