"""Language identification API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from app.config import settings
from app.lid import (
    InvalidAudioError,
    LanguageDetectionError,
    LanguageIdentifier,
    get_language_identifier,
)

router = APIRouter(prefix="/api/v1/language", tags=["language"])


class LanguageDetectionResponse(BaseModel):
    """Response payload for automatic spoken language identification."""

    language_code: str
    language_name: str
    confidence: float | None = None
    transcript: str


@router.post("/detect", response_model=LanguageDetectionResponse)
async def detect_language(
    file: UploadFile = File(...),
    identifier: LanguageIdentifier = Depends(get_language_identifier),
) -> LanguageDetectionResponse:
    """Automatically detect spoken language and transcript from an uploaded audio file."""
    content_type = (file.content_type or "").lower()
    if content_type and not (
        content_type.startswith("audio/")
        or content_type in {"application/octet-stream", "video/webm", "application/ogg"}
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{file.content_type}'. Upload an audio file.",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    if len(audio_bytes) > settings.max_audio_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Audio file exceeds maximum allowed size of "
                f"{settings.max_audio_upload_bytes // (1024 * 1024)} MB."
            ),
        )

    try:
        result = identifier.identify_audio_bytes(audio_bytes)
    except InvalidAudioError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LanguageDetectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return LanguageDetectionResponse(
        language_code=result.primary_language,
        language_name=result.language_name or result.primary_language,
        confidence=result.confidence,
        transcript=result.transcript,
    )
