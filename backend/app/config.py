"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Runtime settings for the PolyVoice AI backend."""

    app_name: str = "PolyVoice AI"
    app_env: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = ["*"]

    # Audio pipeline defaults
    sample_rate_hz: int = 16000
    channels: int = 1
    frame_duration_ms: int = 20

    # Whisper Language Identification defaults (CPU / 8 GB RAM friendly)
    whisper_model_size: str = "tiny"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = 4
    max_audio_upload_bytes: int = 25 * 1024 * 1024

    # Context-aware translation API settings (OpenAI-compatible endpoint)
    translation_api_url: str = ""
    translation_api_key: str = ""
    translation_model: str = "llama-3.1-8b-instant"
    translation_timeout_s: float = 15.0

    # Text-to-Speech defaults
    tts_default_sample_rate_hz: int = 24000

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_ENV_FILE), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

