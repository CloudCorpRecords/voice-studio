from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from server.backends.base import SynthResult, TTSBackend
from server.config import settings

# Auto long-form when script is longer than a short reply.
LONG_FORM_CHAR_THRESHOLD = 400
TARGET_CHUNK_CHARS = 220
MAX_CHUNK_CHARS = 320
CROSSFADE_MS = 30


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_script(text: str, *, target_chars: int = TARGET_CHUNK_CHARS, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long narration into speakable chunks near target_chars."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if s.strip()]
    if not sentences:
        return [cleaned]

    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            # Hard-wrap oversized sentences on commas/spaces
            parts = re.split(r"(?<=,)\s+|\s+", sent)
            piece = ""
            for p in parts:
                cand = f"{piece} {p}".strip() if piece else p
                if len(cand) > max_chars and piece:
                    chunks.append(piece)
                    piece = p
                else:
                    piece = cand
            if piece:
                chunks.append(piece)
            continue
        cand = f"{buf} {sent}".strip() if buf else sent
        if len(cand) > target_chars and buf:
            chunks.append(buf.strip())
            buf = sent
        else:
            buf = cand
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def crossfade_concat(parts: list[np.ndarray], *, sample_rate: int, fade_ms: int = CROSSFADE_MS) -> np.ndarray:
    if not parts:
        return np.zeros(1, dtype=np.float32)
    if len(parts) == 1:
        return parts[0].astype(np.float32).reshape(-1)

    fade = max(1, int(sample_rate * fade_ms / 1000.0))
    out = parts[0].astype(np.float32).reshape(-1)
    for nxt in parts[1:]:
        nxt = nxt.astype(np.float32).reshape(-1)
        n = min(fade, len(out), len(nxt))
        if n <= 0:
            out = np.concatenate([out, nxt])
            continue
        fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, n, dtype=np.float32)
        mixed = out[-n:] * fade_out + nxt[:n] * fade_in
        out = np.concatenate([out[:-n], mixed, nxt[n:]])
    return out


def should_use_long_form(text: str, *, long_form: bool | None = None) -> bool:
    if long_form is True:
        return True
    if long_form is False:
        return False
    return len(text.strip()) >= LONG_FORM_CHAR_THRESHOLD


def synthesize_long_form(
    *,
    backend: TTSBackend,
    text: str,
    language: str,
    ref_audio: Path,
    ref_text: str,
    out_path: Path,
    model_id: str | None,
    adapter_path: Path | str | None = None,
) -> tuple[SynthResult, dict]:
    """Synthesize chunk-by-chunk and stitch with a short crossfade."""
    chunks = split_script(text)
    if not chunks:
        raise ValueError("empty long-form text")

    tmp_dir = settings.outputs_dir / "_longform" / uuid.uuid4().hex[:12]
    tmp_dir.mkdir(parents=True, exist_ok=True)

    audio_parts: list[np.ndarray] = []
    sample_rate = 24000
    ttfa_s: float | None = None
    t0 = time.perf_counter()
    chunk_meta: list[dict] = []
    model_name = model_id or ""

    try:
        for i, piece in enumerate(chunks):
            chunk_path = tmp_dir / f"{i:03d}.wav"
            result = backend.synthesize(
                text=piece,
                language=language,
                ref_audio=ref_audio,
                ref_text=ref_text,
                out_path=chunk_path,
                model_id=model_id,
                adapter_path=adapter_path,
            )
            if ttfa_s is None:
                # First-chunk time-to-first-audio (worker TTFA) + wall to first result
                wall_first = time.perf_counter() - t0
                ttfa_s = float(result.ttfa_s) if result.ttfa_s is not None else wall_first
            samples, sr = sf.read(str(chunk_path), dtype="float32", always_2d=False)
            audio_parts.append(np.asarray(samples, dtype=np.float32).reshape(-1))
            sample_rate = int(sr or result.sample_rate or sample_rate)
            model_name = result.model or model_name
            chunk_meta.append(
                {
                    "i": i,
                    "chars": len(piece),
                    "duration_s": result.duration_s,
                    "latency_s": result.latency_s,
                    "text": piece[:120],
                }
            )
    finally:
        # Keep failed partials only if needed for debug; clean on success below
        pass

    stitched = crossfade_concat(audio_parts, sample_rate=sample_rate)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stitched, sample_rate)
    latency = time.perf_counter() - t0
    duration = float(len(stitched) / sample_rate) if sample_rate else 0.0

    # Cleanup chunk wavs
    for p in tmp_dir.glob("*.wav"):
        p.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    result = SynthResult(
        path=out_path,
        sample_rate=sample_rate,
        duration_s=duration,
        latency_s=latency,
        backend=getattr(backend, "name", "mlx"),
        model=model_name,
        ttfa_s=ttfa_s,
    )
    info = {
        "long_form": True,
        "chunk_count": len(chunks),
        "chunks": chunk_meta,
        "crossfade_ms": CROSSFADE_MS,
        "threshold_chars": LONG_FORM_CHAR_THRESHOLD,
    }
    return result, info
