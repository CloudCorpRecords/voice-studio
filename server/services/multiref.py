from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from server.services.audio import TARGET_SR, convert_to_ref_wav, probe, report_dict


def refs_dir(voice_dir: Path) -> Path:
    d = voice_dir / "refs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_ref_files(voice_dir: Path) -> list[Path]:
    d = voice_dir / "refs"
    if not d.exists():
        primary = voice_dir / "ref.wav"
        return [primary] if primary.exists() else []
    files = sorted(d.glob("*.wav"))
    if files:
        return files
    primary = voice_dir / "ref.wav"
    return [primary] if primary.exists() else []


def add_ref(voice_dir: Path, source_audio: Path) -> dict:
    dest_dir = refs_dir(voice_dir)
    idx = len(list(dest_dir.glob("*.wav")))
    out = dest_dir / f"{idx:02d}.wav"
    report = convert_to_ref_wav(source_audio, out)
    # Keep primary ref.wav as fused preview for backends that take one file.
    fuse_refs(voice_dir)
    return {"index": idx, "path": str(out.name), "audio": report_dict(report)}


def fuse_refs(voice_dir: Path, max_refs: int = 4) -> Path:
    """Concatenate up to N cleaned refs with 250ms silence for stabler cloning."""
    files = list_ref_files(voice_dir)[:max_refs]
    if not files:
        raise FileNotFoundError("no reference clips")
    chunks: list[np.ndarray] = []
    silence = np.zeros(int(TARGET_SR * 0.25), dtype=np.float32)
    for i, path in enumerate(files):
        audio, sr = sf.read(str(path), dtype="float32")
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sr != TARGET_SR:
            # refs should already be 24k; skip exotic cases by re-converting
            tmp = voice_dir / "_tmp_fuse.wav"
            convert_to_ref_wav(path, tmp)
            samples, _ = sf.read(str(tmp), dtype="float32")
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            tmp.unlink(missing_ok=True)
        chunks.append(samples)
        if i < len(files) - 1:
            chunks.append(silence)
    fused = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    out = voice_dir / "ref.wav"
    sf.write(str(out), fused, TARGET_SR)
    # Mirror probe into meta is caller's job
    return out


def ensure_primary_from_legacy(voice_dir: Path) -> None:
    primary = voice_dir / "ref.wav"
    d = refs_dir(voice_dir)
    if primary.exists() and not list(d.glob("*.wav")):
        shutil.copy2(primary, d / "00.wav")
