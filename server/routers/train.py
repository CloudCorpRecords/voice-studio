from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.services import train as train_service

router = APIRouter(prefix="/api/train", tags=["train"])


class TrainRequest(BaseModel):
    voice_id: str
    max_steps: int = Field(default=20, ge=10, le=400)
    quality: str = Field(default="quality", description="Preferred talk model after bake")
    run_lora: bool = Field(
        default=False,
        description="Archive unused talker LoRA (slow). Off by default — bake is fuse+warm only.",
    )


@router.post("/voice")
async def train_voice(body: TrainRequest):
    """Fast bake: fuse multi-refs, normalize, warm MLX. Optional LoRA archive (off-infer)."""
    if body.quality not in ("fast", "quality"):
        raise HTTPException(400, "quality must be fast|quality")
    try:
        meta = await asyncio.to_thread(
            train_service.bake_voice,
            body.voice_id,
            max_steps=body.max_steps,
            quality=body.quality,
            run_lora=body.run_lora,
        )
        return {"ok": True, "voice": meta}
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc
