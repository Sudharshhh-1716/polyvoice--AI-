"""Bidirectional speech translation pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.asr import BaseSpeechRecognizer, SpeechRecognizer
from app.audio import AudioProcessor, BaseAudioProcessor
from app.context import BaseContextManager, ConversationContextManager
from app.lid import BaseLanguageIdentifier, LanguageIdentifier
from app.schemas import AudioChunk, ConversationTurn, SynthesizedAudio, Transcript, TranslationResult
from app.translation import BaseTranslator, Translator
from app.tts import BaseSpeechSynthesizer, SpeechSynthesizer
from app.vad import BaseVAD, VoiceActivityDetector


@dataclass(slots=True)
class PipelineTurnResult:
    """Rich output for a single processed speech segment in a live call."""

    speaker_id: str
    source_language: str
    target_language: str | None
    source_text: str
    translated_text: str | None = None
    synthesized: SynthesizedAudio | None = None
    notice: str | None = None


@dataclass
class SpeechTranslationPipeline:
    """Coordinates Audio -> VAD -> LID -> ASR -> Context -> Translation -> TTS."""

    audio_processor: BaseAudioProcessor = field(default_factory=AudioProcessor)
    vad: BaseVAD = field(default_factory=VoiceActivityDetector)
    lid: BaseLanguageIdentifier = field(default_factory=LanguageIdentifier)
    asr: BaseSpeechRecognizer = field(default_factory=SpeechRecognizer)
    context: BaseContextManager = field(default_factory=ConversationContextManager)
    translator: BaseTranslator = field(default_factory=Translator)
    tts: BaseSpeechSynthesizer = field(default_factory=SpeechSynthesizer)

    def process_chunk(self, chunk: AudioChunk) -> list[SynthesizedAudio]:
        """Process an incoming audio chunk and return translated audio for the peer."""
        results = self.process_chunk_with_events(chunk)
        return [item.synthesized for item in results if item.synthesized is not None]

    def process_chunk_with_events(self, chunk: AudioChunk) -> list[PipelineTurnResult]:
        """Process an audio chunk and return live captions, translations, and audio."""
        normalized = self.audio_processor.normalize(chunk)
        segments = self.vad.process_chunk(normalized)
        outputs: list[PipelineTurnResult] = []

        for segment in segments:
            detection = self.lid.identify(segment)
            self.context.update_speaker_language(
                chunk.session_id,
                chunk.speaker_id,
                detection.primary_language,
            )

            if detection.transcript.strip():
                source_text = detection.transcript.strip()
                source_language = detection.primary_language
                transcript = Transcript(text=source_text, language=detection, is_final=True)
            else:
                transcript = self.asr.transcribe(segment, language_hint=detection)
                source_text = transcript.text.strip()
                source_language = transcript.language.primary_language

            if not source_text:
                continue
            target_language = self.context.get_target_language(
                chunk.session_id,
                chunk.speaker_id,
            )

            if not target_language:
                outputs.append(
                    PipelineTurnResult(
                        speaker_id=chunk.speaker_id,
                        source_language=source_language,
                        target_language=target_language,
                        source_text=source_text,
                    )
                )
                continue

            if target_language == source_language:
                synthesized = None
                notice = None
                try:
                    synthesized = self.tts.synthesize(
                        TranslationResult(
                            source_text=source_text,
                            translated_text=source_text,
                            source_language=source_language,
                            target_language=target_language,
                        )
                    )
                except Exception as exc:
                    notice = str(exc)

                outputs.append(
                    PipelineTurnResult(
                        speaker_id=chunk.speaker_id,
                        source_language=source_language,
                        target_language=target_language,
                        source_text=source_text,
                        translated_text=source_text,
                        synthesized=synthesized,
                        notice=notice,
                    )
                )
                continue

            recent_turns = self.context.get_recent_turns(chunk.session_id, limit=10)
            try:
                translation = self.translator.translate(
                    transcript,
                    target_language=target_language,
                    context_turns=recent_turns,
                )
            except Exception as exc:
                outputs.append(
                    PipelineTurnResult(
                        speaker_id=chunk.speaker_id,
                        source_language=source_language,
                        target_language=target_language,
                        source_text=source_text,
                        notice=str(exc),
                    )
                )
                continue

            self.context.add_turn(
                chunk.session_id,
                ConversationTurn(
                    speaker_id=chunk.speaker_id,
                    source_language=translation.source_language,
                    target_language=translation.target_language,
                    source_text=translation.source_text,
                    translated_text=translation.translated_text,
                ),
            )

            synthesized: SynthesizedAudio | None = None
            notice: str | None = None
            try:
                synthesized = self.tts.synthesize(translation)
            except Exception as exc:
                notice = str(exc)

            outputs.append(
                PipelineTurnResult(
                    speaker_id=chunk.speaker_id,
                    source_language=translation.source_language,
                    target_language=translation.target_language,
                    source_text=translation.source_text,
                    translated_text=translation.translated_text,
                    synthesized=synthesized,
                    notice=notice,
                )
            )

        return outputs
