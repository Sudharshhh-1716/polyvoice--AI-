"""Audio processing module: WAV decoding, resampling, mono downmix, and framing."""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod

import numpy as np

from app.config import settings
from app.schemas import AudioChunk


class BaseAudioProcessor(ABC):
    """Contract for normalizing and framing incoming/outgoing audio."""

    @abstractmethod
    def normalize(self, chunk: AudioChunk) -> AudioChunk:
        """Convert audio to canonical 16-bit mono PCM at the configured sample rate."""


class AudioProcessor(BaseAudioProcessor):
    """Lightweight numpy-based audio normalizer and framer (CPU / low-RAM)."""

    def __init__(
        self,
        target_sample_rate_hz: int | None = None,
        target_channels: int | None = None,
    ) -> None:
        self.target_sample_rate_hz = target_sample_rate_hz or settings.sample_rate_hz
        self.target_channels = target_channels or settings.channels

    def normalize(self, chunk: AudioChunk) -> AudioChunk:
        """Decode WAV if needed, downmix to mono, and resample to target_sample_rate_hz."""
        if not chunk.data:
            raise ValueError("AudioChunk data is empty.")

        samples, sample_rate_hz, channels = self._decode_pcm_or_wav(
            chunk.data,
            default_rate=chunk.sample_rate_hz,
            default_channels=chunk.channels,
        )

        if channels > 1 and self.target_channels == 1:
            samples = samples.reshape(-1, channels).mean(axis=1)

        if sample_rate_hz != self.target_sample_rate_hz and len(samples) > 0:
            duration_s = len(samples) / float(sample_rate_hz)
            target_len = max(1, int(round(duration_s * self.target_sample_rate_hz)))
            old_idx = np.linspace(0.0, len(samples) - 1, num=len(samples), dtype=np.float64)
            new_idx = np.linspace(0.0, len(samples) - 1, num=target_len, dtype=np.float64)
            samples = np.interp(new_idx, old_idx, samples)

        pcm_int16 = np.clip(np.round(samples), -32768, 32767).astype("<i2")
        return AudioChunk(
            session_id=chunk.session_id,
            speaker_id=chunk.speaker_id,
            data=pcm_int16.tobytes(),
            sample_rate_hz=self.target_sample_rate_hz,
            channels=self.target_channels,
            timestamp_ms=chunk.timestamp_ms,
        )

    def _decode_pcm_or_wav(
        self,
        data: bytes,
        default_rate: int,
        default_channels: int,
    ) -> tuple[np.ndarray, int, int]:
        if data.startswith(b"RIFF") and len(data) >= 44:
            with wave.open(io.BytesIO(data), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sampwidth = wav_file.getsampwidth()
                sample_rate_hz = wav_file.getframerate()
                frames = wav_file.readframes(wav_file.getnframes())
            if sampwidth != 2:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit).")
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float64)
            return samples, sample_rate_hz, channels

        if len(data) % (2 * max(1, default_channels)) != 0:
            raise ValueError("Raw PCM byte length does not align with 16-bit samples.")

        samples = np.frombuffer(data, dtype="<i2").astype(np.float64)
        return samples, default_rate, default_channels
