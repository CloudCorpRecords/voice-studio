from __future__ import annotations

"""Hybrid Underkeel TTS backend (Phase C spike).

Today Underkeel is a text GGUF Metal runtime. Qwen3-TTS Talker is Qwen3 that
emits codec tokens — the long-term path is native `qwen3-tts` arch support in
Underkeel. Until that lands, this backend:

1. Prefer calling a future Underkeel `/v1/audio/speech` if present.
2. Otherwise fall back to Qwen3-TTS PyTorch/MPS and tag the result so the
   studio can keep a single backend switch.

See docs/UNDERKEEL_TTS_SPIKE.md for the Metal Talker plan.
"""

import threading
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from server.backends.base import SynthResult, TTSBackend
from server.backends.qwen3_tts import backend as qwen_backend
from server.config import settings


class UnderkeelTTSBackend(TTSBackend):
    name = "underkeel"

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def available(self) -> bool:
        # Hybrid is available whenever Qwen path works, even if Underkeel TTS
        # native endpoint is still missing.
        return qwen_backend.available()

    def _try_native(self, text: str, voice_id: str, out_path: Path) -> SynthResult | None:
        url = f"{settings.underkeel_url}/v1/audio/speech"
        payload = {
            "model": "qwen3-tts",
            "voice": voice_id,
            "input": text,
            "response_format": "wav",
        }
        try:
            with httpx.Client(timeout=5.0) as client:
                # Probe quickly; many installs will 404/501 until Phase C lands.
                probe = client.get(f"{settings.underkeel_url}/v1/models")
                if probe.status_code >= 400:
                    return None
            with httpx.Client(timeout=300.0) as client:
                t0 = time.perf_counter()
                r = client.post(url, json=payload)
                if r.status_code in (404, 501):
                    return None
                r.raise_for_status()
                latency = time.perf_counter() - t0
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(r.content)
                audio, sr = sf.read(str(out_path), dtype="float32")
                duration = float(len(np.asarray(audio).reshape(-1)) / float(sr))
                return SynthResult(
                    path=out_path,
                    sample_rate=int(sr),
                    duration_s=duration,
                    latency_s=latency,
                    backend="underkeel-native",
                    model="qwen3-tts",
                )
        except Exception:  # noqa: BLE001
            return None

    def synthesize(
        self,
        *,
        text: str,
        language: str,
        ref_audio: Path,
        ref_text: str,
        out_path: Path,
        model_id: str | None = None,
        adapter_path: Path | str | None = None,
    ) -> SynthResult:
        # voice id encoded in parent folder name when coming from library
        voice_hint = ref_audio.parent.name
        with self._lock:
            native = self._try_native(text, voice_hint, out_path)
            if native is not None:
                return native
            result = qwen_backend.synthesize(
                text=text,
                language=language,
                ref_audio=ref_audio,
                ref_text=ref_text,
                out_path=out_path,
                model_id=model_id,
                adapter_path=adapter_path,
            )
            return SynthResult(
                path=result.path,
                sample_rate=result.sample_rate,
                duration_s=result.duration_s,
                latency_s=result.latency_s,
                backend="underkeel-hybrid",
                model=result.model,
            )


backend = UnderkeelTTSBackend()
