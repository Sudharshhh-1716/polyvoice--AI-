"""Text-to-Speech (TTS) synthesis module."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable

from app.config import settings
from app.schemas import SynthesizedAudio, TranslationResult

# Default neural voices for common PolyVoice AI target languages via edge-tts.
DEFAULT_EDGE_VOICES: dict[str, str] = {
    "en": "en-US-AriaNeural",
    "ta": "ta-IN-PallaviNeural",
    "hi": "hi-IN-SwaraNeural",
    "te": "te-IN-ShrutiNeural",
    "ml": "ml-IN-SobhanaNeural",
    "kn": "kn-IN-SapnaNeural",
    "fr": "fr-FR-DeniseNeural",
    "es": "es-ES-ElviraNeural",
    "de": "de-DE-KatjaNeural",
    "ja": "ja-JP-NanamiNeural",
}


class TextToSpeechError(RuntimeError):
    """Raised when speech synthesis fails or no TTS backend is available."""


class BaseSpeechSynthesizer(ABC):
    """Contract for synthesizing translated text into natural speech audio."""

    @abstractmethod
    def synthesize(self, translation: TranslationResult) -> SynthesizedAudio:
        """Generate speech audio for the translated text in the target language."""


class SpeechSynthesizer(BaseSpeechSynthesizer):
    """Lightweight TTS synthesizer (uses edge-tts lazily or an injected synth function)."""

    def __init__(
        self,
        synthesizer_fn: Callable[[str, str], bytes] | None = None,
        sample_rate_hz: int | None = None,
    ) -> None:
        self._synthesizer_fn = synthesizer_fn
        self.sample_rate_hz = sample_rate_hz or settings.tts_default_sample_rate_hz

    def synthesize(self, translation: TranslationResult) -> SynthesizedAudio:
        """Synthesize translated_text into audio bytes in target_language."""
        text = translation.translated_text.strip()
        if not text:
            raise ValueError("Cannot synthesize empty translated text.")

        target_lang = translation.target_language.strip().lower()
        if self._synthesizer_fn is not None:
            audio_bytes = self._synthesizer_fn(text, target_lang)
        else:
            audio_bytes = self._synthesize_with_edge_tts(text, target_lang)

        if not audio_bytes:
            raise TextToSpeechError("TTS backend returned empty audio.")

        return SynthesizedAudio(
            audio=audio_bytes,
            sample_rate_hz=self.sample_rate_hz,
            language=target_lang,
        )

    @staticmethod
    def _synthesize_with_edge_tts(text: str, language_code: str) -> bytes:
        try:
            import edge_tts
        except ImportError as exc:
            raise TextToSpeechError(
                "edge-tts is not installed. Install edge-tts or inject a TTS backend."
            ) from exc

        voice = DEFAULT_EDGE_VOICES.get(language_code, "en-US-AriaNeural")

        async def _run() -> bytes:
            communicate = edge_tts.Communicate(text=text, voice=voice)
            chunks = bytearray()
            async for message in communicate.stream():
                if message.get("type") == "audio":
                    chunks.extend(message["data"])
            return bytes(chunks)

        try:
            return asyncio.run(_run())
        except RuntimeError:
            # Fallback if called from within an active event loop.
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(_run())
            finally:
                loop.close()
        except Exception as exc:
            raise TextToSpeechError(f"TTS synthesis failed: {exc}") from exc
