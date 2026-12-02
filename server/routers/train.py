from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.services import train as train_service

router = APIRouter(prefix="/api/train", tags=["train"])


class TrainRequest(BaseModel):
    voice_id: str
    max_steps: int = Field(default=40, ge=10, le=400)
    quality: str = Field(default="quality", description="Preferred talk model after bake")


@router.post("/voice")
async def train_voice(body: TrainRequest):
    """Bake a voice for human-like talk: fuse multi-refs, warm 1.7B, archive LoRA off-infer."""
    if body.quality not in ("fast", "quality"):
        raise HTTPException(400, "quality must be fast|quality")
    try:
        meta = await asyncio.to_thread(
            train_service.bake_voice,
            body.voice_id,
            max_steps=body.max_steps,
            quality=body.quality,
        )
        return {"ok": True, "voice": meta}
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc
