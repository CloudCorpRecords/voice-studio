from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.config import settings
from server.routers import agent, bench, helpers, math_api, speech, train, voices

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("voice_studio")


async def _warm_mlx_models() -> None:
    from server.backends.mlx_tts import backend as mlx_backend

    if not mlx_backend.available():
        logger.warning("MLX backend unavailable — skip startup warm")
        return
    for label, model_id in (
        ("fast", settings.mlx_model_fast),
        ("quality", settings.mlx_model_quality),
    ):
        try:
            await asyncio.to_thread(mlx_backend.warm, model_id)
            logger.info("MLX %s warm: %s", label, model_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLX %s warm failed: %s", label, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_warm_mlx_models())
    try:
        yield
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="Voice Studio", version="0.4.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(voices.router)
app.include_router(speech.router)
app.include_router(helpers.router)
app.include_router(bench.router)
app.include_router(agent.router)
app.include_router(train.router)
app.include_router(math_api.router)

app.mount("/media/outputs", StaticFiles(directory=settings.outputs_dir), name="outputs")
app.mount("/media/voices", StaticFiles(directory=settings.voices_dir), name="voices_media")


@app.get("/api/health")
def health():
    from server.services import synth as synth_service

    return {
        "ok": True,
        "voices_dir": str(settings.voices_dir),
        "underkeel_url": settings.underkeel_url,
        "engine": synth_service.engine_status(),
    }


web_dist = settings.root / "apps" / "web" / "dist"
if web_dist.exists():
    app.mount("/assets", StaticFiles(directory=web_dist / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(web_dist / "index.html")


def run() -> None:
    import uvicorn

    uvicorn.run(
        "server.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
