from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from server.config import settings
from server.services import agent_talk
from server.services import underkeel_client
from server.services import whisper_asr
from server.services import voices as voice_service
from server.services.audio import convert_to_ref_wav

router = APIRouter(prefix="/api/agent", tags=["agent"])


class AgentTurnRequest(BaseModel):
    message: str
    voice: str | None = None
    quality: str = "fast"
    backend: str = "mlx"
    llm_model: str | None = Field(
        default=None,
        description="Underkeel / OpenAI-compatible chat model id (brain)",
    )
    rewrite_speech: bool = Field(
        default=True,
        description="Rewrite sentences after the first for spoken naturalness",
    )
    system: str = Field(
        default=(
            "You are a concise local voice assistant. "
            "Reply in 1-3 natural spoken sentences. No markdown, no bullets."
        )
    )


@router.post("/turn")
async def agent_turn(body: AgentTurnRequest):
    """Stream LLM → first-sentence TTS ASAP → stitch remaining sentences."""
    if not body.message.strip():
        raise HTTPException(400, "message required")
    voice = body.voice
    if not voice:
        default = voice_service.default_voice()
        if not default:
            raise HTTPException(400, "no voice available — create a clone first")
        voice = default["id"]
    llm_model = body.llm_model or settings.underkeel_model
    try:
        result = await agent_talk.streamed_voice_reply(
            message=body.message.strip(),
            voice_id=voice,
            backend_name=body.backend,
            quality=body.quality or "fast",
            llm_model=llm_model,
            system=body.system,
            rewrite_speech=body.rewrite_speech,
        )
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc
    return {
        "user": body.message,
        "reply": result["reply"],
        "audio": result["audio"],
        "voice_id": voice,
        "llm_model": llm_model,
        "brain": settings.underkeel_url,
        "mouth": body.backend,
        "streamed": True,
    }


@router.post("/voice-turn")
async def agent_voice_turn(
    audio: UploadFile = File(...),
    voice: str = Form(""),
    quality: str = Form("fast"),
    backend: str = Form("mlx"),
    llm_model: str = Form(""),
):
    """Mic → ASR → streamed Underkeel → TTS. Full offline agent hop."""
    suffix = Path(audio.filename or "turn.webm").suffix or ".webm"
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    cleaned = Path(tempfile.mkstemp(suffix=".wav")[1])
    try:
        await asyncio.to_thread(convert_to_ref_wav, tmp_path, cleaned)
        user_text = await asyncio.to_thread(whisper_asr.transcribe, cleaned)
        if not user_text.strip():
            raise HTTPException(400, "could not transcribe speech")
        return await agent_turn(
            AgentTurnRequest(
                message=user_text,
                voice=voice or None,
                quality=quality or "fast",
                backend=backend or "mlx",
                llm_model=llm_model or None,
            )
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        cleaned.unlink(missing_ok=True)
