from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 24000


@dataclass
class AudioReport:
    path: Path
    duration_s: float
    sample_rate: int
    peak: float
    rms: float
    warnings: list[str]


def _which_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found — install with: brew install ffmpeg")
    return path


def convert_to_ref_wav(src: Path, dest: Path) -> AudioReport:
    """Normalize any browser/upload audio into clean 24 kHz mono WAV for cloning."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _which_ffmpeg()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-c:a",
        "pcm_s16le",
        # light loudness normalize; keeps dynamics but lifts quiet phone mics
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11,highpass=f=80,lowpass=f=12000",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-800:]}")
    shutil.move(str(tmp_path), str(dest))
    return probe(dest)


def probe(path: Path) -> AudioReport:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration = float(len(samples) / sr) if sr else 0.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
    warnings: list[str] = []
    if duration < 3.0:
        warnings.append("Reference is under 3 seconds — clone quality will be weak. Record 8–20s.")
    elif duration < 8.0:
        warnings.append("Short reference. 10–20 seconds of clean speech usually clones better.")
    if duration > 45.0:
        warnings.append("Long reference (>45s). Trim to the cleanest 15–25 seconds for faster, stabler clones.")
    if peak < 0.05:
        warnings.append("Very quiet recording. Move closer to the mic or speak louder.")
    if peak > 0.98:
        warnings.append("Possible clipping. Re-record a bit quieter.")
    if rms < 0.01:
        warnings.append("Mostly silence detected. Check the microphone permission.")
    return AudioReport(
        path=path,
        duration_s=duration,
        sample_rate=int(sr),
        peak=peak,
        rms=rms,
        warnings=warnings,
    )


def loudness_normalize_wav(path: Path, *, peak_target: float = 0.70) -> AudioReport:
    """Peak-normalize a WAV toward ~-3 dBFS without introducing clipping."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 1e-6:
        gain = min(peak_target / peak, 4.0)
        samples = np.clip(samples * gain, -0.99, 0.99)
        sf.write(str(path), samples, int(sr))
    return probe(path)


def report_dict(report: AudioReport) -> dict:
    return {
        "duration_s": report.duration_s,
        "sample_rate": report.sample_rate,
        "peak": report.peak,
        "rms": report.rms,
        "warnings": report.warnings,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
