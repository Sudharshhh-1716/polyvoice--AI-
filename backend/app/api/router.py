"""Top-level API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes.health import router as health_router
from app.api.routes.language import router as language_router
from app.api.routes.telephony import router as telephony_router
from app.api.routes.ws import router as ws_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(language_router)
api_router.include_router(telephony_router)
api_router.include_router(ws_router)

