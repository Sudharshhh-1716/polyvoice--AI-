"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service liveness information."""
    return {"status": "ok", "service": settings.app_name}

