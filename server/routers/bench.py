from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.backends.registry import BACKENDS, list_backends
from server.config import settings
from server.services import synth as synth_service
from server.services import underkeel_client
from server.services import voices as voice_service

router = APIRouter(prefix="/api/bench", tags=["bench"])

DEFAULT_SCRIPT = (
    "Local voice should feel private and fast. "
    "Numbers like 3.6 and phrases with commas, questions? Yes — and excitement!"
)


class BenchRequest(BaseModel):
    voice_id: str
    text: str = DEFAULT_SCRIPT
    backends: list[str] = Field(default_factory=lambda: ["qwen3-tts", "cosyvoice3", "underkeel"])
    language: str | None = None
    summarize: bool = True


def _scripts() -> list[dict]:
    script_dir = settings.benches_dir / "scripts"
    rows = []
    for path in sorted(script_dir.glob("*.txt")):
        rows.append({"id": path.stem, "text": path.read_text(encoding="utf-8").strip()})
    if not rows:
        default = script_dir / "default.txt"
        default.write_text(DEFAULT_SCRIPT + "\n", encoding="utf-8")
        rows.append({"id": "default", "text": DEFAULT_SCRIPT})
    return rows


@router.get("/scripts")
def list_scripts():
    return {"scripts": _scripts()}


@router.get("/runs")
def list_runs():
    runs = []
    for path in sorted((settings.benches_dir / "runs").glob("*.json"), reverse=True):
        runs.append(json.loads(path.read_text()))
    return {"runs": runs}


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    path = settings.benches_dir / "runs" / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(404, "run not found")
    return json.loads(path.read_text())


@router.post("/run")
async def run_bench(body: BenchRequest):
    try:
        voice_service.get_voice(body.voice_id)
    except KeyError:
        raise HTTPException(404, "voice not found") from None

    results = []
    for backend_name in body.backends:
        if backend_name not in BACKENDS:
            results.append({"backend": backend_name, "ok": False, "error": "unknown backend"})
            continue
        backend = BACKENDS[backend_name]
        if not backend.available():
            results.append({"backend": backend_name, "ok": False, "error": "backend unavailable"})
            continue
        try:
            row = await synth_service.synthesize_voice(
                text=body.text,
                voice_id=body.voice_id,
                backend_name=backend_name,
                language=body.language,
            )
            results.append({"ok": True, **row})
        except Exception as exc:  # noqa: BLE001
            results.append({"backend": backend_name, "ok": False, "error": str(exc)})

    run_id = uuid.uuid4().hex[:12]
    report = {
        "id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "voice_id": body.voice_id,
        "text": body.text,
        "backends_requested": body.backends,
        "backends_available": list_backends(),
        "results": results,
        "summary": None,
    }
    if body.summarize:
        try:
            report["summary"] = await underkeel_client.summarize_bench(json.dumps(report, indent=2))
        except underkeel_client.UnderkeelError as exc:
            report["summary"] = f"(Underkeel summary unavailable: {exc})"

    out = settings.benches_dir / "runs" / f"{run_id}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report