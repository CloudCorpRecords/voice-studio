from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from server.config import settings
from server.services import underkeel_client
from server.services import whisper_asr
from server.services import synth as synth_service
from server.services import voices as voice_service
from server.services.audio import convert_to_ref_wav

router = APIRouter(prefix="/api/agent", tags=["agent"])


class AgentTurnRequest(BaseModel):
    message: str
    voice: str | None = None
    quality: str = "quality"
    backend: str = "mlx"
    llm_model: str | None = Field(
        default=None,
        description="Underkeel / OpenAI-compatible chat model id (brain)",
    )
    system: str = Field(
        default=(
            "You are a concise local voice assistant. "
            "Reply in 1-3 natural spoken sentences. No markdown, no bullets."
        )
    )


@router.post("/turn")
async def agent_turn(body: AgentTurnRequest):
    """Offline voice-agent loop: LLM brain (Underkeel) → local TTS mouth."""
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
        reply = await underkeel_client.chat(
            body.message.strip(),
            system=body.system,
            model=llm_model,
        )
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc
    audio = await synth_service.synthesize_voice(
        text=reply,
        voice_id=voice,
        backend_name=body.backend,
        quality=body.quality,
    )
    return {
        "user": body.message,
        "reply": reply,
        "audio": audio,
        "voice_id": voice,
        "llm_model": llm_model,
        "brain": settings.underkeel_url,
        "mouth": body.backend,
    }


@router.post("/voice-turn")
async def agent_voice_turn(
    audio: UploadFile = File(...),
    voice: str = Form(""),
    quality: str = Form("quality"),
    backend: str = Form("mlx"),
    llm_model: str = Form(""),
):
    """Mic → ASR → Underkeel → TTS. Full offline agent hop."""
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
                quality=quality,
                backend=backend or "mlx",
                llm_model=llm_model or None,
            )
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        cleaned.unlink(missing_ok=True)
