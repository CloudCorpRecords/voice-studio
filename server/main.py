from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.config import settings
from server.routers import agent, bench, helpers, speech, train, voices

app = FastAPI(title="Voice Studio", version="0.3.0")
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