"""FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api.router import api_router
from app.config import settings

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
STATIC_MANIFEST = STATIC_DIR / "manifest.json"


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.debug,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router)

    @application.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @application.get("/manifest.json", include_in_schema=False)
    def web_manifest() -> FileResponse:
        return FileResponse(STATIC_MANIFEST, media_type="application/manifest+json")

    return application


app = create_app()

