from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.services import underkeel_client

router = APIRouter(prefix="/api/helpers", tags=["helpers"])


class ScriptRequest(BaseModel):
    seconds: int = Field(default=15, ge=5, le=60)
    language: str = "English"


class RewriteRequest(BaseModel):
    text: str


class SummarizeRequest(BaseModel):
    report_json: str


@router.get("/underkeel")
async def underkeel_status():
    return await underkeel_client.health()


@router.post("/recording-script")
async def recording_script(body: ScriptRequest):
    try:
        text = await underkeel_client.suggest_recording_script(body.seconds, body.language)
        return {"text": text}
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/rewrite-speech")
async def rewrite_speech(body: RewriteRequest):
    try:
        text = await underkeel_client.rewrite_for_speech(body.text)
        return {"text": text}
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/summarize-bench")
async def summarize_bench(body: SummarizeRequest):
    try:
        text = await underkeel_client.summarize_bench(body.report_json)
        return {"text": text}
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc