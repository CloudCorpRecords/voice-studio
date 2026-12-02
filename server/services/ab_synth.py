from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from server.config import settings
from server.services import synth as synth_service
from server.services import voices as voice_service
from server.services.quality import score_candidate


async def synthesize_best_of(
    *,
    text: str,
    voice_id: str,
    backend_name: str = "qwen3-tts",
    language: str | None = None,
    quality: str = "quality",
    n: int = 2,
) -> dict:
    n = max(1, min(4, n))
    ref_audio, _ = voice_service.voice_paths(voice_id)
    candidates = []
    for i in range(n):
        row = await synth_service.synthesize_voice(
            text=text,
            voice_id=voice_id,
            backend_name=backend_name,
            language=language,
            quality=quality,
        )
        gen_path = settings.root / row["path"]
        scores = await asyncio.to_thread(
            score_candidate,
            text=text,
            ref_wav=ref_audio,
            gen_wav=gen_path,
        )
        candidates.append({**row, "scores": scores, "candidate_index": i})

    ranked = sorted(candidates, key=lambda c: c["scores"]["composite"], reverse=True)
    winner = ranked[0]
    report = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "voice_id": voice_id,
        "text": text,
        "backend": backend_name,
        "quality": quality,
        "winner_id": winner["id"],
        "candidates": ranked,
        "winner": winner,
    }
    out = settings.benches_dir / "runs" / f"ab-{report['id']}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
