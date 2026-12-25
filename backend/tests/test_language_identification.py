"""Mocked unit and API tests for automatic spoken language identification."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from app.lid import (
    InvalidAudioError,
    LanguageDetectionError,
    LanguageIdentifier,
    get_language_identifier,
)
from app.main import app
from app.schemas import VoiceSegment


@dataclass
class _FakeSegment:
    text: str


@dataclass
class _FakeInfo:
    language: str | None
    language_probability: float | None


class _FakeWhisperModel:
    def __init__(
        self,
        language: str | None = "ta",
        probability: float | None = 0.94,
        texts: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.language = language
        self.probability = probability
        self.texts = texts if texts is not None else ["Vanakkam", "eppadi irukkeenga"]
        self.error = error
        self.calls = 0

    def transcribe(self, audio, language=None, task="transcribe", vad_filter=True):
        self.calls += 1
        assert language is None  # Must always auto-detect without manual language selection
        if self.error is not None:
            raise self.error
        segments = [_FakeSegment(text=t) for t in self.texts]
        info = _FakeInfo(language=self.language, language_probability=self.probability)
        return iter(segments), info


def test_lazy_model_loading() -> None:
    """Model factory must not be called at initialization, only on first detection."""
    factory_calls = 0
    fake_model = _FakeWhisperModel(language="en", probability=0.98, texts=["Hello world"])

    def _factory() -> _FakeWhisperModel:
        nonlocal factory_calls
        factory_calls += 1
        return fake_model

    identifier = LanguageIdentifier(model_factory=_factory)
    assert factory_calls == 0

    first = identifier.identify_audio_bytes(b"RIFFfakewavbytes")
    assert factory_calls == 1
    assert first.primary_language == "en"
    assert first.language_name == "English"
    assert first.confidence == 0.98
    assert first.transcript == "Hello world"

    second = identifier.identify_audio_bytes(b"RIFFfakewavbytes")
    assert factory_calls == 1
    assert second.primary_language == "en"


@pytest.mark.parametrize(
    ("code", "expected_name", "texts", "expected_transcript"),
    [
        ("ta", "Tamil", ["Vanakkam", "nanba"], "Vanakkam nanba"),
        ("fr", "French", ["Bonjour tout le monde"], "Bonjour tout le monde"),
        ("ja", "Japanese", ["こんにちは"], "こんにちは"),
    ],
)
def test_multilingual_detection(
    code: str,
    expected_name: str,
    texts: list[str],
    expected_transcript: str,
) -> None:
    """Verify automatic detection works across any Whisper-supported language."""
    fake_model = _FakeWhisperModel(language=code, probability=0.91, texts=texts)
    identifier = LanguageIdentifier(model_factory=lambda: fake_model)

    result = identifier.identify_audio_bytes(b"RIFFdummy")
    assert result.primary_language == code
    assert result.language_name == expected_name
    assert result.confidence == 0.91
    assert result.transcript == expected_transcript


def test_identify_voice_segment_wraps_raw_pcm() -> None:
    """Verify VoiceSegment with raw 16-bit PCM bytes is accepted by identify()."""
    fake_model = _FakeWhisperModel(language="en", probability=0.88, texts=["Testing"])
    identifier = LanguageIdentifier(model_factory=lambda: fake_model)
    segment = VoiceSegment(
        session_id="s1",
        speaker_id="a",
        audio=b"\x00\x01\x02\x03",
        start_ms=0,
        end_ms=20,
        sample_rate_hz=16000,
    )

    result = identifier.identify(segment)
    assert result.primary_language == "en"
    assert result.transcript == "Testing"


def test_empty_audio_raises_invalid_audio_error() -> None:
    """Empty audio must fail fast without loading the Whisper model."""
    called = False

    def _factory() -> _FakeWhisperModel:
        nonlocal called
        called = True
        return _FakeWhisperModel()

    identifier = LanguageIdentifier(model_factory=_factory)
    with pytest.raises(InvalidAudioError):
        identifier.identify_audio_bytes(b"")
    assert not called


def test_corrupt_audio_raises_invalid_audio_error() -> None:
    """Decode failures from PyAV/faster-whisper map to InvalidAudioError."""
    fake_model = _FakeWhisperModel(error=RuntimeError("Invalid data found when processing input"))
    identifier = LanguageIdentifier(model_factory=lambda: fake_model)

    with pytest.raises(InvalidAudioError):
        identifier.identify_audio_bytes(b"not-real-audio")


def test_missing_language_raises_detection_error() -> None:
    """Empty detected language maps to LanguageDetectionError."""
    fake_model = _FakeWhisperModel(language=None, probability=None, texts=[])
    identifier = LanguageIdentifier(model_factory=lambda: fake_model)

    with pytest.raises(LanguageDetectionError):
        identifier.identify_audio_bytes(b"RIFFsilence")


def test_api_detect_language_success() -> None:
    """POST /api/v1/language/detect returns language_code, language_name, confidence, transcript."""
    fake_model = _FakeWhisperModel(language="ta", probability=0.95, texts=["Vanakkam"])
    fake_identifier = LanguageIdentifier(model_factory=lambda: fake_model)
    app.dependency_overrides[get_language_identifier] = lambda: fake_identifier

    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/language/detect",
            files={"file": ("sample.wav", b"RIFFfakewav", "audio/wav")},
        )
        assert response.status_code == 200
        assert response.json() == {
            "language_code": "ta",
            "language_name": "Tamil",
            "confidence": 0.95,
            "transcript": "Vanakkam",
        }
    finally:
        app.dependency_overrides.clear()


def test_api_detect_language_empty_file_returns_400() -> None:
    """Empty uploaded audio file returns HTTP 400."""
    fake_identifier = LanguageIdentifier(model_factory=_FakeWhisperModel)
    app.dependency_overrides[get_language_identifier] = lambda: fake_identifier

    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/language/detect",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert response.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_api_detect_language_unsupported_content_type_returns_400() -> None:
    """Non-audio content type returns HTTP 400."""
    fake_identifier = LanguageIdentifier(model_factory=_FakeWhisperModel)
    app.dependency_overrides[get_language_identifier] = lambda: fake_identifier

    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/language/detect",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 400
    finally:
        app.dependency_overrides.clear()
