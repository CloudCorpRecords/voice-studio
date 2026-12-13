from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.config import settings
from server.services.audio import convert_to_ref_wav, probe, report_dict
from server.services.coach import MIN_DURATION
from server.services import multiref


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _voice_dir(voice_id: str) -> Path:
    return settings.voices_dir / voice_id


def compute_human_like_ready(meta: dict[str, Any]) -> bool:
    bake = meta.get("bake") or {}
    refs = int(meta.get("ref_count") or bake.get("ref_count") or 0)
    fused = float(
        bake.get("fused_duration_s")
        or (meta.get("audio") or {}).get("duration_s")
        or 0.0
    )
    if "human_like_ready" in meta and meta["human_like_ready"] is not None:
        return bool(meta["human_like_ready"])
    if "human_like_ready" in bake and bake["human_like_ready"] is not None:
        return bool(bake["human_like_ready"])
    return refs >= 2 and fused >= MIN_DURATION


def _enrich(meta: dict[str, Any]) -> dict[str, Any]:
    out = dict(meta)
    out["human_like_ready"] = compute_human_like_ready(meta)
    return out


def list_voices() -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []
    for path in sorted(settings.voices_dir.iterdir()):
        meta = path / "meta.json"
        if path.is_dir() and meta.exists():
            voices.append(_enrich(json.loads(meta.read_text())))
    return voices


def get_voice(voice_id: str) -> dict[str, Any]:
    meta_path = _voice_dir(voice_id) / "meta.json"
    if not meta_path.exists():
        raise KeyError(voice_id)
    return _enrich(json.loads(meta_path.read_text()))


def create_voice(
    *,
    name: str,
    source_audio: Path,
    ref_text: str,
    language: str = "English",
    tags: list[str] | None = None,
    make_default: bool = False,
) -> dict[str, Any]:
    voice_id = uuid.uuid4().hex[:12]
    dest = _voice_dir(voice_id)
    dest.mkdir(parents=True, exist_ok=False)
    ref_path = dest / "ref.wav"
    # Caller should pass already-normalized 24 kHz mono WAV (see routers/voices.py).
    if source_audio.resolve() != ref_path.resolve():
        shutil.copy2(source_audio, ref_path)
    report = probe(ref_path)
    multiref.ensure_primary_from_legacy(dest)
    (dest / "ref.txt").write_text(ref_text.strip() + "\n", encoding="utf-8")
    meta = {
        "id": voice_id,
        "name": name.strip() or voice_id,
        "language": language,
        "tags": tags or [],
        "created_at": _now(),
        "updated_at": _now(),
        "default": False,
        "ref_audio": "ref.wav",
        "ref_text": ref_text.strip(),
        "audio": report_dict(report),
        "ref_count": len(multiref.list_ref_files(dest)),
        "human_like_ready": False,
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if make_default:
        set_default(voice_id)
        meta = get_voice(voice_id)
    return meta


def update_voice(voice_id: str, **fields: Any) -> dict[str, Any]:
    # Read raw meta so we persist without enrichment-only keys unless provided.
    meta_path = _voice_dir(voice_id) / "meta.json"
    if not meta_path.exists():
        raise KeyError(voice_id)
    meta = json.loads(meta_path.read_text())
    allowed = {"name", "language", "tags", "ref_text", "category", "description"}
    for key, value in fields.items():
        if key in allowed and value is not None:
            meta[key] = value
    meta["updated_at"] = _now()
    dest = _voice_dir(voice_id)
    if "ref_text" in fields and fields["ref_text"] is not None:
        (dest / "ref.txt").write_text(str(fields["ref_text"]).strip() + "\n", encoding="utf-8")
        # transcript change invalidates any on-disk prompt cache marker
        meta["prompt_cache_epoch"] = _now()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return _enrich(meta)


def delete_voice(voice_id: str) -> None:
    dest = _voice_dir(voice_id)
    if not dest.exists():
        raise KeyError(voice_id)
    shutil.rmtree(dest)


def set_default(voice_id: str) -> dict[str, Any]:
    get_voice(voice_id)  # ensure exists
    for voice in list_voices():
        path = _voice_dir(voice["id"]) / "meta.json"
        data = json.loads(path.read_text())
        data["default"] = voice["id"] == voice_id
        data["updated_at"] = _now()
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return get_voice(voice_id)


def default_voice() -> dict[str, Any] | None:
    voices = list_voices()
    for voice in voices:
        if voice.get("default"):
            return voice
    return voices[0] if voices else None


def voice_paths(voice_id: str) -> tuple[Path, str]:
    meta = get_voice(voice_id)
    dest = _voice_dir(voice_id)
    return dest / meta["ref_audio"], meta["ref_text"]


def add_reference_clip(voice_id: str, source_audio: Path, ref_text: str | None = None) -> dict[str, Any]:
    dest = _voice_dir(voice_id)
    if not dest.exists():
        raise KeyError(voice_id)
    multiref.ensure_primary_from_legacy(dest)
    info = multiref.add_ref(dest, source_audio)
    meta = get_voice(voice_id)
    if ref_text and ref_text.strip():
        # Append transcript fragments for multi-ref fusion text
        existing = meta.get("ref_text", "")
        merged = (existing + " " + ref_text.strip()).strip()
        meta["ref_text"] = merged
        (dest / "ref.txt").write_text(merged + "\n", encoding="utf-8")
    meta["audio"] = info["audio"]
    meta["ref_count"] = len(multiref.list_ref_files(dest))
    meta["updated_at"] = _now()
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def export_voice_zip(voice_id: str, out_path: Path) -> Path:
    dest = _voice_dir(voice_id)
    if not dest.exists():
        raise KeyError(voice_id)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=f"{voice_id}/{path.relative_to(dest).as_posix()}")
    return out_path


def import_voice_zip(zip_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        meta_name = next((n for n in names if n.endswith("meta.json")), None)
        if not meta_name:
            raise ValueError("zip missing meta.json")
        prefix = meta_name.rsplit("/", 1)[0] if "/" in meta_name else ""
        tmp = settings.outputs_dir / f"import-{uuid.uuid4().hex}"
        tmp.mkdir(parents=True, exist_ok=True)
        zf.extractall(tmp)
        src = tmp / prefix if prefix else tmp
        meta = json.loads((src / "meta.json").read_text())
        voice_id = uuid.uuid4().hex[:12]
        dest = _voice_dir(voice_id)
        shutil.copytree(src, dest)
        # Re-normalize imported ref if present
        raw = dest / meta.get("ref_audio", "ref.wav")
        if raw.exists():
            convert_to_ref_wav(raw, dest / "ref.wav")
            meta["ref_audio"] = "ref.wav"
        meta["id"] = voice_id
        meta["default"] = False
        meta["updated_at"] = _now()
        meta["human_like_ready"] = compute_human_like_ready(meta)
        (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        shutil.rmtree(tmp, ignore_errors=True)
        return _enrich(meta)
