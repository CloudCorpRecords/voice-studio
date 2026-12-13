from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from server.backends.registry import get_backend
from server.config import settings
from server.services import longform
from server.services import synth as synth_service
from server.services import underkeel_client
from server.services import voices as voice_service

_SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s+|$)")


def _pop_complete_sentences(buf: str) -> tuple[list[str], str]:
    """Split completed sentences from a streaming buffer; return (sentences, remainder)."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(buf):
        piece = buf[start : match.end()].strip()
        if piece:
            sentences.append(piece)
        start = match.end()
    return sentences, buf[start:]


async def _synth_sentence(
    *,
    text: str,
    backend_name: str,
    language: str,
    ref_audio: Path,
    ref_text: str,
    model_id: str | None,
) -> tuple[np.ndarray, int, float | None, str]:
    backend = get_backend(backend_name)
    out_path = settings.outputs_dir / f"_agent_{uuid.uuid4().hex[:10]}.wav"
    result = await asyncio.to_thread(
        backend.synthesize,
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
        out_path=out_path,
        model_id=model_id,
        adapter_path=None,
    )
    samples, sr = sf.read(str(out_path), dtype="float32", always_2d=False)
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    out_path.unlink(missing_ok=True)
    return audio, int(sr or result.sample_rate or 24000), result.ttfa_s, result.model


async def streamed_voice_reply(
    *,
    message: str,
    voice_id: str,
    backend_name: str = "mlx",
    quality: str = "fast",
    llm_model: str | None = None,
    system: str | None = None,
    rewrite_speech: bool = True,
) -> dict:
    """Stream LLM tokens, TTS each sentence ASAP, stitch with crossfade."""
    meta = voice_service.get_voice(voice_id)
    ref_audio, ref_text = voice_service.voice_paths(voice_id)
    language = meta.get("language") or "English"
    model_id = synth_service.resolve_model_id(quality, None, backend_name)
    llm_model = llm_model or settings.underkeel_model
    system = system or (
        "You are a concise local voice assistant. "
        "Reply in 1-3 natural spoken sentences. No markdown, no bullets."
    )

    t0 = time.perf_counter()
    buf = ""
    spoken_texts: list[str] = []
    audio_parts: list[np.ndarray] = []
    sample_rate = 24000
    model_name = model_id or ""
    ttfa_s: float | None = None
    tts_ttfa_s: float | None = None

    async def _speak(sent: str, *, allow_rewrite: bool) -> None:
        nonlocal sample_rate, model_name, ttfa_s, tts_ttfa_s
        speak = sent
        # Never rewrite the first sentence — that would add a full LLM RTT before TTFA.
        if rewrite_speech and allow_rewrite:
            try:
                speak = (await underkeel_client.rewrite_for_speech(sent)).strip() or sent
            except underkeel_client.UnderkeelError:
                speak = sent
        spoken_texts.append(speak)
        audio, sr, chunk_ttfa, model_name = await _synth_sentence(
            text=speak,
            backend_name=backend_name,
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text,
            model_id=model_id,
        )
        sample_rate = sr
        audio_parts.append(audio)
        if ttfa_s is None:
            ttfa_s = time.perf_counter() - t0
            tts_ttfa_s = chunk_ttfa

    async for delta in underkeel_client.chat_stream(message, system=system, model=llm_model):
        buf += delta
        done, buf = _pop_complete_sentences(buf)
        for sent in done:
            await _speak(sent, allow_rewrite=bool(spoken_texts))

    tail = buf.strip()
    if tail:
        await _speak(tail, allow_rewrite=bool(spoken_texts))

    if not audio_parts:
        raise RuntimeError("agent produced no speakable text")

    stitched = longform.crossfade_concat(audio_parts, sample_rate=sample_rate)
    out_path = settings.outputs_dir / f"{uuid.uuid4().hex}.wav"
    sf.write(str(out_path), stitched, sample_rate)
    latency = time.perf_counter() - t0
    duration = float(len(stitched) / sample_rate) if sample_rate else 0.0
    reply = " ".join(spoken_texts).strip()

    payload = {
        "id": out_path.stem,
        "path": str(out_path.relative_to(settings.root)),
        "url": f"/media/outputs/{out_path.name}",
        "sample_rate": sample_rate,
        "duration_s": duration,
        "latency_s": latency,
        "ttfa_s": ttfa_s,
        "tts_ttfa_s": tts_ttfa_s,
        "rtf": (latency / duration) if duration > 0 else 0.0,
        "backend": backend_name,
        "model": model_name,
        "voice_id": voice_id,
        "text": reply,
        "quality": quality,
        "long_form": False,
        "streamed_sentences": len(spoken_texts),
        "human_like_ready": bool(meta.get("human_like_ready")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ref_warnings": (meta.get("audio") or {}).get("warnings") or [],
    }
    (settings.outputs_dir / f"{out_path.stem}.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return {"reply": reply, "audio": payload}
