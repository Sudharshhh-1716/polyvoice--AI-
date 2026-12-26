"""Voice Activity Detection (VAD) module with adaptive noise floor and ZCR filtering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from app.schemas import AudioChunk, VoiceSegment


class BaseVAD(ABC):
    """Contract for detecting speech boundaries in an audio stream."""

    @abstractmethod
    def process_chunk(self, chunk: AudioChunk) -> list[VoiceSegment]:
        """Accept an audio chunk and emit completed speech segments, if any."""


@dataclass
class _SpeakerBuffer:
    in_speech: bool = False
    speech_bytes: bytearray = field(default_factory=bytearray)
    speech_start_ms: int = 0
    last_voice_ms: int = 0
    stream_ms: int = 0
    noise_floor_rms: float = 120.0
    sample_rate_hz: int = 16000


class VoiceActivityDetector(BaseVAD):
    """Stateful per-speaker adaptive-SNR + ZCR VAD for rejecting background noise."""

    def __init__(
        self,
        energy_threshold: float = 400.0,
        silence_hangover_ms: int = 900,
        min_speech_ms: int = 1000,
        max_segment_ms: int = 15000,
    ) -> None:
        self.energy_threshold = energy_threshold
        self.silence_hangover_ms = silence_hangover_ms
        self.min_speech_ms = min_speech_ms
        self.max_segment_ms = max_segment_ms
        self._buffers: dict[tuple[str, str], _SpeakerBuffer] = {}

    def process_chunk(self, chunk: AudioChunk) -> list[VoiceSegment]:
        """Buffer speech frames per (session_id, speaker_id) and emit completed segments."""
        if not chunk.data:
            return []

        samples = np.frombuffer(chunk.data, dtype="<i2").astype(np.float32)
        if samples.size == 0:
            return []

        rms = float(np.sqrt(np.mean(samples * samples)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(samples))))) if samples.size > 1 else 0.0
        duration_ms = max(1, int(round((samples.size / float(chunk.sample_rate_hz)) * 1000)))

        key = (chunk.session_id, chunk.speaker_id)
        buf = self._buffers.setdefault(key, _SpeakerBuffer(sample_rate_hz=chunk.sample_rate_hz))
        chunk_start_ms = chunk.timestamp_ms if chunk.timestamp_ms > buf.stream_ms else buf.stream_ms
        chunk_end_ms = chunk_start_ms + duration_ms
        buf.stream_ms = chunk_end_ms
        emitted: list[VoiceSegment] = []

        # Adaptive threshold above ambient noise + upper ZCR cap (rejects hiss/static).
        adaptive_threshold = max(self.energy_threshold, buf.noise_floor_rms * 2.5)
        is_speech_frame = rms >= adaptive_threshold and zcr <= 0.45

        if is_speech_frame:
            if not buf.in_speech:
                buf.in_speech = True
                buf.speech_start_ms = chunk_start_ms
                buf.speech_bytes.clear()
            buf.speech_bytes.extend(chunk.data)
            buf.last_voice_ms = chunk_end_ms

            if chunk_end_ms - buf.speech_start_ms >= self.max_segment_ms:
                emitted.append(self._flush_buffer(key, buf, chunk_end_ms))
        elif buf.in_speech:
            buf.speech_bytes.extend(chunk.data)
            if chunk_end_ms - buf.last_voice_ms >= self.silence_hangover_ms:
                segment = self._flush_buffer(key, buf, chunk_end_ms)
                if segment.end_ms - segment.start_ms >= self.min_speech_ms:
                    emitted.append(segment)
        else:
            # Update ambient noise floor slowly when idle.
            buf.noise_floor_rms = 0.9 * buf.noise_floor_rms + 0.1 * rms

        return emitted

    def flush(self, session_id: str, speaker_id: str) -> VoiceSegment | None:
        """Force-flush any buffered speech for a speaker (e.g., on disconnect)."""
        key = (session_id, speaker_id)
        buf = self._buffers.get(key)
        if not buf or not buf.in_speech or not buf.speech_bytes:
            return None
        segment = self._flush_buffer(key, buf, buf.last_voice_ms)
        if segment.end_ms - segment.start_ms < self.min_speech_ms:
            return None
        return segment

    def _flush_buffer(
        self,
        key: tuple[str, str],
        buf: _SpeakerBuffer,
        end_ms: int,
    ) -> VoiceSegment:
        session_id, speaker_id = key
        segment = VoiceSegment(
            session_id=session_id,
            speaker_id=speaker_id,
            audio=bytes(buf.speech_bytes),
            start_ms=buf.speech_start_ms,
            end_ms=end_ms,
            sample_rate_hz=buf.sample_rate_hz,
        )
        buf.in_speech = False
        buf.speech_bytes.clear()
        return segment
