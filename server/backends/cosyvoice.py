from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from server.backends.base import SynthResult, TTSBackend


class CosyVoiceBackend(TTSBackend):
    """Optional Fun-CosyVoice 3 peer for bench comparisons.

    Loaded lazily. If the package is not installed, `available()` is False and
    the bench UI still lists it as unavailable.
    """

    name = "cosyvoice3"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None

    def available(self) -> bool:
        try:
            import importlib.util

            return importlib.util.find_spec("cosyvoice") is not None
        except Exception:  # noqa: BLE001
            return False

    def _load(self):
        if self._model is not None:
            return self._model
        # Fun-CosyVoice 3 packaging varies; keep import soft-fail friendly.
        try:
            from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore

            self._model = AutoModel(model_dir="FunAudioLLM/Fun-CosyVoice3-0.5B")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "CosyVoice 3 is not installed or failed to load. "
                "Install Fun-CosyVoice separately to enable this bench peer."
            ) from exc
        return self._model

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
        del language, model_id, adapter_path  # CosyVoice auto-detects; model_id unused for now
        with self._lock:
            model = self._load()
            t0 = time.perf_counter()
            chunks = []
            sr = 24000
            for result in model.inference_zero_shot(text, ref_text, str(ref_audio), stream=False):
                wav = result["tts_speech"]
                if hasattr(wav, "numpy"):
                    wav = wav.numpy()
                chunks.append(np.asarray(wav).reshape(-1))
                sr = int(result.get("sample_rate", sr))
            latency = time.perf_counter() - t0
            audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, np.float32)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, sr)
            duration = float(len(audio) / float(sr)) if sr else 0.0
            return SynthResult(
                path=out_path,
                sample_rate=sr,
                duration_s=duration,
                latency_s=latency,
                backend=self.name,
                model=model_id or "Fun-CosyVoice3-0.5B",
            )


backend = CosyVoiceBackend()