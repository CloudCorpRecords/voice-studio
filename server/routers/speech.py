from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from server.backends.mlx_tts import backend as mlx_backend
from server.backends.qwen3_tts import backend as qwen_backend
from server.backends.registry import list_backends
from server.config import settings
from server.services import ab_synth
from server.services import synth as synth_service
from server.services import voices as voice_service

router = APIRouter(tags=["speech"])


class SpeechRequest(BaseModel):
    model: str = Field(default="mlx", description="Backend id: mlx (fast) | qwen3-tts | underkeel")
    voice: str | None = Field(default=None, description="Voice id; default voice if omitted")
    input: str
    language: str | None = None
    model_id: str | None = None
    quality: str | None = Field(default="quality", description="quality | fast")
    best_of: int = Field(default=1, ge=1, le=4)
    long_form: bool | None = Field(
        default=None,
        description="Force chunked long-form stitch; default auto when text is long",
    )


class PreloadRequest(BaseModel):
    quality: str = "quality"
    model_id: str | None = None
    backend: str = "mlx"


def _resolve_voice_backend(body: SpeechRequest) -> tuple[str, str, str | None, str]:
    if not body.input.strip():
        raise HTTPException(400, "input text is empty")
    voice_id = body.voice
    if not voice_id:
        default = voice_service.default_voice()
        if not default:
            raise HTTPException(400, "no voice selected and no default voice")
        voice_id = default["id"]
    backend = body.model
    if backend.startswith("Qwen/"):
        model_id = backend
        backend = "qwen3-tts"
    else:
        model_id = body.model_id
    quality = body.quality or settings.default_quality
    if quality not in ("quality", "fast"):
        raise HTTPException(400, "quality must be 'quality' or 'fast'")
    return voice_id, backend, model_id, quality


@router.get("/api/backends")
def backends():
    return {
        "backends": list_backends(),
        "defaults": {
            "backend": settings.default_backend,
            "qwen_model": settings.qwen_model,
            "qwen_model_fast": settings.qwen_model_fast,
            "mlx_model_fast": settings.mlx_model_fast,
            "mlx_model_quality": settings.mlx_model_quality,
            "quality": settings.default_quality,
        },
        "engine": synth_service.engine_status(),
    }


@router.get("/api/engine")
def engine():
    return synth_service.engine_status()


@router.get("/api/outputs")
def outputs(limit: int = 20):
    return {"outputs": synth_service.list_recent_outputs(limit)}


@router.post("/api/preload")
async def preload(body: PreloadRequest):
    backend = body.backend or "mlx"
    try:
        if backend == "mlx":
            model_id = body.model_id or synth_service.resolve_model_id(body.quality, None, "mlx")
            status = await asyncio.to_thread(mlx_backend.warm, model_id)
            return {"ok": True, "status": status, "backend": "mlx"}
        model_id = body.model_id or synth_service.resolve_model_id(body.quality, None, "qwen3-tts")
        status = await asyncio.to_thread(qwen_backend.preload, model_id)
        return {"ok": True, "status": status, "backend": "qwen3-tts"}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@router.post("/api/synthesize")
async def synthesize(body: SpeechRequest):
    voice_id, backend, model_id, quality = _resolve_voice_backend(body)
    try:
        if body.best_of > 1:
            report = await ab_synth.synthesize_best_of(
                text=body.input.strip(),
                voice_id=voice_id,
                backend_name=backend,
                language=body.language,
                quality=quality,
                n=body.best_of,
            )
            winner = report["winner"]
            return {**winner, "ab": report}
        return await synth_service.synthesize_voice(
            text=body.input.strip(),
            voice_id=voice_id,
            backend_name=backend,
            language=body.language,
            model_id=model_id,
            quality=quality,
            long_form=body.long_form,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@router.post("/api/synthesize/stream")
async def synthesize_stream(body: SpeechRequest):
    """SSE progress channel — hybrid streaming until native chunked PCM lands."""
    voice_id, backend, model_id, quality = _resolve_voice_backend(body)

    async def events():
        yield _sse({"type": "status", "message": "warming", "ttfa_mode": "hybrid"})
        try:
            if body.best_of > 1:
                yield _sse({"type": "status", "message": f"generating best-of-{body.best_of}"})
                report = await ab_synth.synthesize_best_of(
                    text=body.input.strip(),
                    voice_id=voice_id,
                    backend_name=backend,
                    language=body.language,
                    quality=quality,
                    n=body.best_of,
                )
                yield _sse({"type": "result", "audio": report["winner"], "ab": report})
            else:
                yield _sse({"type": "status", "message": "generating"})
                result = await synth_service.synthesize_voice(
                    text=body.input.strip(),
                    voice_id=voice_id,
                    backend_name=backend,
                    language=body.language,
                    model_id=model_id,
                    quality=quality,
                    long_form=body.long_form,
                )
                yield _sse({"type": "result", "audio": result})
        except Exception as exc:  # noqa: BLE001
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(events(), media_type="text/event-stream")


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/v1/audio/speech")
async def openai_speech(body: SpeechRequest):
    """OpenAI-compatible TTS endpoint for local product DX."""
    result = await synthesize(body)
    # If AB wrapper, still return winner wav bytes
    path = settings.root / result["path"]
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.get("/v1/voices")
def openai_voices():
    return {"data": voice_service.list_voices(), "object": "list"}
