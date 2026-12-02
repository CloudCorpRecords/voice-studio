from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from server.config import settings


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    return WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")


def _load_mono_16k(path: Path) -> np.ndarray:
    """Load audio without PyAV (av 19 breaks faster-whisper decode_audio)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr != 16000:
        # Linear resample — good enough for short push-to-talk clips
        duration = len(samples) / float(sr)
        target = max(1, int(duration * 16000))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
    return samples


def transcribe(path: Path, language: str | None = "en") -> str:
    model = _model()
    audio = _load_mono_16k(path)
    # vad_filter drops short push-to-talk clips; beam_size=5 helps quiet refs
    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return text
