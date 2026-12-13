"""Math Creator API entrypoint — no TTS/torch required.

Prefer: ./lab start
Full voice studio: python -m server.main (needs requirements.txt)
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from server.config import settings
from server.routers import helpers, math_api

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("voice_studio.math")

_STUDIO_HTML = Path(__file__).resolve().parent / "static" / "math_studio.html"

app = FastAPI(title="Voice Studio Math Creator", version="1.8.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(math_api.router)
app.include_router(helpers.router)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "service": "math-creator",
        "version": "1.8.0",
        "math_lab": str(settings.math_lab_dir),
        "studio": "/studio",
    }


@app.get("/")
@app.get("/studio")
def studio_page() -> FileResponse:
    """Premium local landing page — no React build required."""
    return FileResponse(_STUDIO_HTML, media_type="text/html; charset=utf-8")


def run() -> None:
    import uvicorn

    uvicorn.run(
        "server.math_main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
