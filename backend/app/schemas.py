"""Shared data contracts across the PolyVoice AI speech translation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(slots=True)
class AudioChunk:
    """Raw audio payload received from or sent to a call participant."""

    session_id: str
    speaker_id: str
    data: bytes
    sample_rate_hz: int = 16000
    channels: int = 1
    timestamp_ms: int = 0


@dataclass(slots=True)
class VoiceSegment:
    """Speech segment isolated by Voice Activity Detection."""

    session_id: str
    speaker_id: str
    audio: bytes
    start_ms: int
    end_ms: int
    sample_rate_hz: int = 16000


@dataclass(slots=True)
class LanguageDetection:
    """Spoken language identification result, supporting code-switching."""

    primary_language: str
    confidence: float | None = None
    language_name: str | None = None
    transcript: str = ""
    secondary_languages: list[str] = field(default_factory=list)
    is_code_switched: bool = False


@dataclass(slots=True)
class Transcript:
    """Speech recognition output for a voice segment."""

    text: str
    language: LanguageDetection
    is_final: bool = True


@dataclass(slots=True)
class TranslationResult:
    """Context-aware translation output."""

    source_text: str
    translated_text: str
    source_language: str
    target_language: str


@dataclass(slots=True)
class SynthesizedAudio:
    """Text-to-speech output audio ready for streaming to the listener."""

    audio: bytes
    sample_rate_hz: int
    language: str


@dataclass(slots=True)
class ConversationTurn:
    """A single recorded turn in a bidirectional call session."""

    speaker_id: str
    source_language: str
    target_language: str
    source_text: str
    translated_text: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

