"""Mocked unit and integration tests for the PolyVoice AI translation pipeline."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import numpy as np
import pytest

from app.asr import SpeechRecognizer
from app.audio import AudioProcessor
from app.context import ConversationContextManager
from app.lid import LanguageIdentifier
from app.pipeline import SpeechTranslationPipeline
from app.schemas import (
    AudioChunk,
    ConversationTurn,
    LanguageDetection,
    Transcript,
    TranslationResult,
    VoiceSegment,
)
from app.translation import TranslationConfigurationError, Translator
from app.tts import SpeechSynthesizer
from app.vad import VoiceActivityDetector


def _make_wav_bytes(samples: np.ndarray, sample_rate_hz: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def test_audio_processor_normalizes_stereo_and_resamples() -> None:
    """AudioProcessor downmixes stereo WAV to 16 kHz mono PCM."""
    stereo_8k = np.tile(np.array([1000, -1000], dtype="<i2"), 800)  # 800 stereo frames = 0.1s at 8kHz
    wav_bytes = _make_wav_bytes(stereo_8k, sample_rate_hz=8000, channels=2)
    chunk = AudioChunk(session_id="s1", speaker_id="alice", data=wav_bytes, sample_rate_hz=8000, channels=2)

    normalized = AudioProcessor(target_sample_rate_hz=16000, target_channels=1).normalize(chunk)
    assert normalized.sample_rate_hz == 16000
    assert normalized.channels == 1
    assert len(normalized.data) == 1600 * 2  # 0.1s at 16 kHz, 16-bit mono


def test_vad_emits_segment_after_speech_and_silence() -> None:
    """VAD buffers speech frames and emits a VoiceSegment after hangover silence."""
    vad = VoiceActivityDetector(energy_threshold=300.0, silence_hangover_ms=100, min_speech_ms=100)
    speech_pcm = (np.ones(1600, dtype="<i2") * 2000).tobytes()  # 100ms loud
    silence_pcm = np.zeros(1600, dtype="<i2").tobytes()  # 100ms silence

    assert vad.process_chunk(AudioChunk("s1", "a", speech_pcm, timestamp_ms=0)) == []
    assert vad.process_chunk(AudioChunk("s1", "a", speech_pcm, timestamp_ms=100)) == []
    segments = vad.process_chunk(AudioChunk("s1", "a", silence_pcm, timestamp_ms=200))
    assert len(segments) == 1
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 300


def test_context_manager_tracks_dynamic_switching_and_peer_language() -> None:
    """ContextManager infers peer language and updates on dynamic language switching."""
    ctx = ConversationContextManager(max_turns=5)
    ctx.update_speaker_language("s1", "alice", "ta")
    assert ctx.get_target_language("s1", "alice") is None

    ctx.update_speaker_language("s1", "bob", "en")
    assert ctx.get_target_language("s1", "alice") == "en"
    assert ctx.get_target_language("s1", "bob") == "ta"

    # Bob switches dynamically from English to Hindi
    ctx.update_speaker_language("s1", "bob", "hi")
    assert ctx.get_target_language("s1", "alice") == "hi"


def test_translator_requires_configuration_when_languages_differ() -> None:
    """Translator raises TranslationConfigurationError if no API URL/key is configured."""
    transcript = Transcript(
        text="Vanakkam",
        language=LanguageDetection(primary_language="ta", confidence=0.95),
    )
    translator = Translator(api_url="", api_key="")
    with pytest.raises(TranslationConfigurationError):
        translator.translate(transcript, target_language="en")


def test_translator_same_language_passthrough() -> None:
    """Translator returns source text directly when source and target languages match."""
    transcript = Transcript(
        text="Hello",
        language=LanguageDetection(primary_language="en", confidence=0.99),
    )
    result = Translator(api_url="", api_key="").translate(transcript, target_language="en")
    assert result.translated_text == "Hello"


def test_tts_synthesizer_with_injected_backend() -> None:
    """SpeechSynthesizer delegates to backend and returns SynthesizedAudio."""
    synth = SpeechSynthesizer(synthesizer_fn=lambda text, lang: f"{lang}:{text}".encode("utf-8"))
    out = synth.synthesize(
        TranslationResult(
            source_text="Vanakkam",
            translated_text="Hello",
            source_language="ta",
            target_language="en",
        )
    )
    assert out.language == "en"
    assert out.audio == b"en:Hello"


@dataclass
class _FakeSeg:
    text: str


@dataclass
class _FakeInfo:
    language: str
    language_probability: float


class _FakeWhisper:
    def __init__(self, lang: str, text: str) -> None:
        self.lang = lang
        self.text = text

    def transcribe(self, audio, language=None, task="transcribe", vad_filter=False):
        return iter([_FakeSeg(text=self.text)]), _FakeInfo(self.lang, 0.96)


def test_end_to_end_bidirectional_pipeline_mocked() -> None:
    """Verify Audio -> VAD -> LID -> ASR -> Context -> Translation -> TTS end-to-end."""
    ctx = ConversationContextManager()
    ctx.update_speaker_language("call-1", "bob", "en")

    class _FakeHTTPClient:
        def post(self, url, headers=None, json=None, timeout=None):
            class _Resp:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {"choices": [{"message": {"content": "Hello, how are you?"}}]}

            return _Resp()

    pipeline = SpeechTranslationPipeline(
        audio_processor=AudioProcessor(),
        vad=VoiceActivityDetector(energy_threshold=300.0, silence_hangover_ms=100, min_speech_ms=100),
        lid=LanguageIdentifier(model_factory=lambda: _FakeWhisper("ta", "Vanakkam eppadi irukkeenga")),
        asr=SpeechRecognizer(model_factory=lambda: _FakeWhisper("ta", "Vanakkam eppadi irukkeenga")),
        context=ctx,
        translator=Translator(
            api_url="https://example.invalid/v1/chat/completions",
            api_key="test-key",
            http_client=_FakeHTTPClient(),
        ),
        tts=SpeechSynthesizer(synthesizer_fn=lambda text, lang: f"{lang}:{text}".encode("utf-8")),
    )

    speech_pcm = (np.ones(3200, dtype="<i2") * 2000).tobytes()  # 200ms speech
    silence_pcm = np.zeros(1600, dtype="<i2").tobytes()  # 100ms silence

    assert pipeline.process_chunk(AudioChunk("call-1", "alice", speech_pcm, timestamp_ms=0)) == []
    outputs = pipeline.process_chunk(AudioChunk("call-1", "alice", silence_pcm, timestamp_ms=200))

    assert len(outputs) == 1
    assert outputs[0].language == "en"
    assert outputs[0].audio == b"en:Hello, how are you?"
    turns = ctx.get_recent_turns("call-1")
    assert len(turns) == 1
    assert isinstance(turns[0], ConversationTurn)
    assert turns[0].translated_text == "Hello, how are you?"
