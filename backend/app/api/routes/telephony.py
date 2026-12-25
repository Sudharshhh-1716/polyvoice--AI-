"""Placeholder endpoints for future cloud telephony bridge integration."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/telephony", tags=["telephony"])


@router.post("/webhook")
def telephony_webhook() -> None:
    """Placeholder webhook for future cellular call bridging."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Cloud telephony bridge is not yet implemented.",
    )

