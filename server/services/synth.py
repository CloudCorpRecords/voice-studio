from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from server.backends.mlx_tts import backend as mlx_backend
from server.backends.qwen3_tts import backend as qwen_backend
from server.backends.registry import get_backend
from server.config import settings
from server.services import longform
from server.services import voices as voice_service

_sem = asyncio.Semaphore(settings.max_concurrent_synth)

QUALITY_MODELS = {
    "quality": settings.qwen_model,
    "fast": settings.qwen_model_fast,
}

MLX_QUALITY_MODELS = {
    "quality": settings.mlx_model_quality,
    "fast": settings.mlx_model_fast,
}


def resolve_model_id(quality: str | None, model_id: str | None, backend_name: str) -> str | None:
    if model_id:
        return model_id
    if backend_name == "mlx" and quality in MLX_QUALITY_MODELS:
        return MLX_QUALITY_MODELS[quality]
    if backend_name in ("qwen3-tts", "underkeel") and quality in QUALITY_MODELS:
        return QUALITY_MODELS[quality]
    return None


def _voice_adapter_path(meta: dict) -> Path | None:
    adapter = meta.get("adapter") or {}
    rel = adapter.get("weights") or adapter.get("path")
    if not rel:
        return None
    path = settings.root / rel if not Path(rel).is_absolute() else Path(rel)
    if (path / "adapters.safetensors").exists():
        return path
    nested = path / "adapters"
    if (nested / "adapters.safetensors").exists():
        return nested
    return path if path.exists() else None


def _human_like_ready(meta: dict) -> bool:
    bake = meta.get("bake") or {}
    refs = int(meta.get("ref_count") or bake.get("ref_count") or 0)
    fused = float((meta.get("audio") or {}).get("duration_s") or bake.get("fused_duration_s") or 0.0)
    return refs >= 2 and fused >= 12.0


async def synthesize_voice(
    *,
    text: str,
    voice_id: str,
    backend_name: str = "mlx",
    language: str | None = None,
    model_id: str | None = None,
    quality: str | None = None,
    long_form: bool | None = None,
) -> dict:
    meta = voice_service.get_voice(voice_id)
    ref_audio, ref_text = voice_service.voice_paths(voice_id)
    lang = language or meta.get("language") or "English"
    out_path = settings.outputs_dir / f"{uuid.uuid4().hex}.wav"
    backend = get_backend(backend_name)
    if quality is None:
        quality = meta.get("preferred_quality") or settings.default_quality
    resolved_model = resolve_model_id(quality, model_id, backend_name)
    # LoRA-on-talker collapses ICL generate — never apply at infer.
    adapter_path = None
    use_long = longform.should_use_long_form(text, long_form=long_form)
    long_info: dict | None = None

    async with _sem:
        if use_long:
            result, long_info = await asyncio.to_thread(
                longform.synthesize_long_form,
                backend=backend,
                text=text,
                language=lang,
                ref_audio=ref_audio,
                ref_text=ref_text,
                out_path=out_path,
                model_id=resolved_model,
                adapter_path=adapter_path,
            )
        else:
            result = await asyncio.to_thread(
                backend.synthesize,
                text=text,
                language=lang,
                ref_audio=ref_audio,
                ref_text=ref_text,
                out_path=out_path,
                model_id=resolved_model,
                adapter_path=adapter_path,
            )

    payload = {
        "id": out_path.stem,
        "path": str(result.path.relative_to(settings.root)),
        "url": f"/media/outputs/{result.path.name}",
        "sample_rate": result.sample_rate,
        "duration_s": result.duration_s,
        "latency_s": result.latency_s,
        "ttfa_s": result.ttfa_s,
        "rtf": result.rtf,
        "backend": result.backend,
        "model": result.model,
        "voice_id": voice_id,
        "text": text,
        "quality": quality,
        "adapter": None,
        "long_form": bool(use_long),
        "chunk_count": (long_info or {}).get("chunk_count"),
        "chunks": (long_info or {}).get("chunks"),
        "human_like_ready": _human_like_ready(meta),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ref_warnings": (meta.get("audio") or {}).get("warnings") or [],
    }
    meta_path = settings.outputs_dir / f"{out_path.stem}.json"
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def list_recent_outputs(limit: int = 20) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(settings.outputs_dir.glob("*.json"), reverse=True):
        try:
            rows.append(json.loads(path.read_text()))
        except Exception:  # noqa: BLE001
            continue
        if len(rows) >= limit:
            break
    return rows


def engine_status() -> dict:
    return {
        "qwen3-tts": qwen_backend.status(),
        "mlx": mlx_backend.status(),
        "quality_models": QUALITY_MODELS,
        "mlx_models": MLX_QUALITY_MODELS,
        "default_backend": settings.default_backend,
        "long_form_threshold_chars": longform.LONG_FORM_CHAR_THRESHOLD,
        "underkeel_model": settings.underkeel_model,
        "underkeel_url": settings.underkeel_url,
    }


def resolve_output(name: str) -> Path:
    path = (settings.outputs_dir / Path(name).name).resolve()
    if not str(path).startswith(str(settings.outputs_dir.resolve())):
        raise ValueError("invalid path")
    if not path.exists():
        raise FileNotFoundError(name)
    return path
