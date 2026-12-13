from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from server.config import settings
from server.services import catalog as catalog_service
from server.services import voices as voice_service
from server.services import whisper_asr
from server.services.audio import convert_to_ref_wav, report_dict
from server.services.coach import COACH_SCRIPT, evaluate_take, verdict_dict

router = APIRouter(prefix="/api/voices", tags=["voices"])


class VoiceUpdate(BaseModel):
    name: str | None = None
    language: str | None = None
    tags: list[str] | None = None
    ref_text: str | None = None
    category: str | None = None
    description: str | None = None


@router.get("")
def list_voices(
    q: str | None = None,
    tag: str | None = None,
    category: str | None = None,
    ready: bool | None = None,
    baked: bool | None = None,
    sort: str = "updated",
):
    if any(v is not None for v in (q, tag, category, ready, baked)) or sort != "updated":
        return catalog_service.catalog_voices(
            q=q, tag=tag, category=category, ready=ready, baked=baked, sort=sort
        )
    return {"voices": voice_service.list_voices()}


@router.get("/catalog")
def voice_catalog(
    q: str | None = None,
    tag: str | None = None,
    category: str | None = None,
    ready: bool | None = None,
    baked: bool | None = None,
    sort: str = "updated",
):
    return catalog_service.catalog_voices(
        q=q, tag=tag, category=category, ready=ready, baked=baked, sort=sort
    )


@router.get("/catalog/presets")
def voice_presets():
    return {"presets": catalog_service.preset_templates()}


@router.post("/catalog/seed")
def seed_voice_catalog():
    return catalog_service.seed_catalog_metadata()


@router.post("/{voice_id}/preset/{preset_id}")
def apply_voice_preset(voice_id: str, preset_id: str):
    try:
        return catalog_service.apply_preset_to_voice(voice_id, preset_id)
    except KeyError as exc:
        raise HTTPException(404, "voice or preset not found") from exc


@router.get("/coach/script")
def coach_script():
    return {
        "script": COACH_SCRIPT,
        "targets": {
            "min_duration_s": 12.0,
            "ideal_duration_s": 18.0,
            "max_duration_s": 35.0,
        },
    }


@router.get("/default")
def get_default():
    voice = voice_service.default_voice()
    if not voice:
        raise HTTPException(404, "no voices yet")
    return voice


@router.post("/transcribe")
async def transcribe_upload(audio: UploadFile = File(...)):
    suffix = Path(audio.filename or "ref.webm").suffix or ".webm"
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as cleaned:
            cleaned_path = Path(cleaned.name)
        report = await asyncio.to_thread(convert_to_ref_wav, tmp_path, cleaned_path)
        text = await asyncio.to_thread(whisper_asr.transcribe, cleaned_path)
        coach = evaluate_take(report, text)
        return {"text": text, "audio": report_dict(report), "coach": verdict_dict(coach)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
        if "cleaned_path" in locals():
            cleaned_path.unlink(missing_ok=True)


@router.post("/analyze")
async def analyze_upload(
    audio: UploadFile = File(...),
    ref_text: str = Form(""),
):
    suffix = Path(audio.filename or "ref.webm").suffix or ".webm"
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as cleaned:
            cleaned_path = Path(cleaned.name)
        report = await asyncio.to_thread(convert_to_ref_wav, tmp_path, cleaned_path)
        coach = evaluate_take(report, ref_text)
        return {"audio": report_dict(report), "coach": verdict_dict(coach)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
        if "cleaned_path" in locals():
            cleaned_path.unlink(missing_ok=True)


@router.post("/import")
async def import_voice(file: UploadFile = File(...)):
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        return voice_service.import_voice_zip(tmp_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.post("")
async def create_voice(
    name: str = Form(...),
    language: str = Form("English"),
    tags: str = Form(""),
    ref_text: str = Form(""),
    make_default: bool = Form(False),
    audio: UploadFile = File(...),
    auto_transcribe: bool = Form(True),
    require_coach_pass: bool = Form(True),
):
    suffix = Path(audio.filename or "ref.webm").suffix or ".webm"
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as cleaned:
            cleaned_path = Path(cleaned.name)
        report = await asyncio.to_thread(convert_to_ref_wav, tmp_path, cleaned_path)
        transcript = ref_text.strip()
        if auto_transcribe and not transcript:
            transcript = await asyncio.to_thread(whisper_asr.transcribe, cleaned_path)
        if not transcript:
            raise HTTPException(400, "ref_text required (or enable auto_transcribe)")
        coach = evaluate_take(report, transcript)
        if require_coach_pass and not coach.passed:
            raise HTTPException(
                400,
                {
                    "message": "Capture coach rejected this take",
                    "coach": verdict_dict(coach),
                    "audio": report_dict(report),
                },
            )
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        meta = voice_service.create_voice(
            name=name,
            source_audio=cleaned_path,
            ref_text=transcript,
            language=language,
            tags=tag_list,
            make_default=make_default,
        )
        meta["audio"] = meta.get("audio") or report_dict(report)
        meta["coach"] = verdict_dict(coach)
        return meta
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
        if "cleaned_path" in locals():
            cleaned_path.unlink(missing_ok=True)


@router.get("/{voice_id}")
def get_voice(voice_id: str):
    try:
        return voice_service.get_voice(voice_id)
    except KeyError:
        raise HTTPException(404, "voice not found") from None


@router.patch("/{voice_id}")
def patch_voice(voice_id: str, body: VoiceUpdate):
    try:
        return voice_service.update_voice(voice_id, **body.model_dump(exclude_unset=True))
    except KeyError:
        raise HTTPException(404, "voice not found") from None


@router.post("/{voice_id}/default")
def make_default(voice_id: str):
    try:
        return voice_service.set_default(voice_id)
    except KeyError:
        raise HTTPException(404, "voice not found") from None


@router.post("/{voice_id}/refs")
async def add_ref(
    voice_id: str,
    audio: UploadFile = File(...),
    ref_text: str = Form(""),
    require_coach_pass: bool = Form(True),
):
    suffix = Path(audio.filename or "ref.webm").suffix or ".webm"
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as cleaned:
            cleaned_path = Path(cleaned.name)
        report = await asyncio.to_thread(convert_to_ref_wav, tmp_path, cleaned_path)
        transcript = ref_text.strip()
        if not transcript:
            transcript = await asyncio.to_thread(whisper_asr.transcribe, cleaned_path)
        coach = evaluate_take(report, transcript)
        if require_coach_pass and not coach.passed:
            raise HTTPException(
                400,
                {
                    "message": "Capture coach rejected this take",
                    "coach": verdict_dict(coach),
                    "audio": report_dict(report),
                },
            )
        meta = voice_service.add_reference_clip(voice_id, cleaned_path, transcript)
        meta["coach"] = verdict_dict(coach)
        return meta
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
        if "cleaned_path" in locals():
            cleaned_path.unlink(missing_ok=True)


@router.delete("/{voice_id}")
def remove_voice(voice_id: str):
    try:
        voice_service.delete_voice(voice_id)
        return {"ok": True}
    except KeyError:
        raise HTTPException(404, "voice not found") from None


@router.get("/{voice_id}/audio")
def voice_audio(voice_id: str):
    try:
        path, _ = voice_service.voice_paths(voice_id)
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    return FileResponse(path, media_type="audio/wav", filename=f"{voice_id}.wav")


@router.get("/{voice_id}/export")
def export_voice(voice_id: str):
    out = settings.outputs_dir / f"voice-{voice_id}-{uuid.uuid4().hex[:6]}.zip"
    try:
        voice_service.export_voice_zip(voice_id, out)
    except KeyError:
        raise HTTPException(404, "voice not found") from None
    return FileResponse(out, media_type="application/zip", filename=out.name)
