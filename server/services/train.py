from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from server.backends.mlx_tts import backend as mlx_backend
from server.config import settings
from server.services import multiref
from server.services.audio import loudness_normalize_wav, probe, report_dict
from server.services.coach import MIN_DURATION, TARGET_DURATION
from server.services import voices as voice_service


def _voice_dir(voice_id: str) -> Path:
    return settings.voices_dir / voice_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_adapter_weights(run_dir: Path) -> Path:
    nested = run_dir / "adapters"
    if (nested / "adapters.safetensors").exists():
        return nested
    if (run_dir / "adapters.safetensors").exists():
        return run_dir
    return nested if nested.exists() else run_dir


def bake_voice(
    voice_id: str,
    *,
    max_steps: int = 20,
    quality: str = "quality",
    run_lora: bool = False,
) -> dict:
    """Fast bake: fuse multi-refs, normalize, warm MLX. Optional LoRA archive (off-infer).

    Default skips LoRA — it is unused at infer (breaks ICL) and was the main bake cost.
    Clone quality comes from long multi-refs + the quality MLX model.
    """
    meta = voice_service.get_voice(voice_id)
    dest = _voice_dir(voice_id)
    refs = multiref.list_ref_files(dest)
    if not refs:
        raise FileNotFoundError("no reference clips — record a 12–20s coach take first")

    tips: list[str] = []
    if len(refs) < 2:
        tips.append("Add a second 12–20s take (Add multi-ref) — two refs clone more human.")

    # Fuse refs into primary ref.wav for backends that take one file
    fused_path = multiref.fuse_refs(dest, max_refs=4)
    fused_report = loudness_normalize_wav(fused_path, peak_target=0.70)
    meta["audio"] = report_dict(fused_report)
    meta["ref_count"] = len(refs)

    if fused_report.duration_s < MIN_DURATION:
        tips.append(
            f"Fused refs are only {fused_report.duration_s:.1f}s — "
            f"aim for ≥{MIN_DURATION:.0f}s (ideal ~{TARGET_DURATION:.0f}s)."
        )

    model_id = settings.mlx_model_quality if quality == "quality" else settings.mlx_model_fast
    bake: dict = {
        "baked_at": _now(),
        "ref_count": len(refs),
        "fused_duration_s": fused_report.duration_s,
        "preferred_quality": quality if quality in ("fast", "quality") else "quality",
        "model_id": model_id,
        "tips": tips,
        "run_lora": bool(run_lora),
        "lora_use_on_infer": False,
        "note": (
            "Fast bake = fuse + normalize + warm MLX. "
            "Talker LoRA is opt-in archive only — applying it collapses ICL generate."
        ),
    }

    if run_lora and fused_report.duration_s >= 2.0:
        text = meta.get("ref_text") or ""
        clips = [{"path": str(path), "text": text} for path in refs]
        run_id = uuid.uuid4().hex[:10]
        out_dir = dest / "adapters" / run_id
        # Mild LoRA — kept off infer; useful as a checkpoint for future merge research
        payload = {
            "model_id": settings.mlx_model_fast,  # archive train on fast checkpoint
            "clips": clips,
            "output_dir": str(out_dir),
            "max_steps": max_steps,
            "learning_rate": 5e-5,
            "grad_accum": 2,
            "lora_r": 8,
            "lora_alpha": 8,
        }
        data = mlx_backend.train(payload)
        if not data.get("ok"):
            raise RuntimeError(data.get("error") or "train failed")
        weights = _resolve_adapter_weights(out_dir)
        meta["adapter"] = {
            "run_id": run_id,
            "path": str(out_dir.relative_to(settings.root)),
            "weights": str(weights.relative_to(settings.root)),
            "model_id": settings.mlx_model_fast,
            "max_steps": max_steps,
            "train_loss": data.get("train_loss"),
            "elapsed_s": data.get("elapsed_s"),
            "trained_at": _now(),
            "use_on_infer": False,
            "validated": False,
            "validation_note": "LoRA-on-talker collapses Qwen3 clone generate; not applied at infer.",
        }
        bake["adapter_run_id"] = run_id
        bake["train_loss"] = data.get("train_loss")
        bake["train_elapsed_s"] = data.get("elapsed_s")

    bake["human_like_ready"] = len(refs) >= 2 and fused_report.duration_s >= MIN_DURATION
    meta["bake"] = bake
    meta["preferred_quality"] = bake["preferred_quality"]
    meta["human_like_ready"] = bake["human_like_ready"]
    meta["updated_at"] = _now()
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Keep both mouths hot so Agent (0.6B) and Studio (1.7B) stay snappy
    warmed: list[str] = []
    warm_errors: list[str] = []
    for mid in (settings.mlx_model_fast, settings.mlx_model_quality):
        try:
            mlx_backend.warm(model_id=mid)
            warmed.append(mid)
        except Exception as exc:  # noqa: BLE001
            warm_errors.append(f"{mid}: {exc}")
    bake["warm"] = bool(warmed)
    bake["warmed_models"] = warmed
    if warm_errors:
        bake["warm_error"] = "; ".join(warm_errors)
    meta["bake"] = bake
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return meta


# Back-compat name used by router
def train_voice(
    voice_id: str,
    *,
    max_steps: int = 20,
    quality: str = "quality",
    run_lora: bool = False,
) -> dict:
    return bake_voice(
        voice_id, max_steps=max_steps, quality=quality, run_lora=run_lora
    )
