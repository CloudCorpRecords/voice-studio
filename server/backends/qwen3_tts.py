from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from server.backends.base import SynthResult, TTSBackend
from server.config import settings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class Qwen3TTSBackend(TTSBackend):
    name = "qwen3-tts"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._loaded_id: str | None = None
        self._prompt_cache: dict[str, object] = {}
        self._loading = False
        self._last_error: str | None = None

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            from qwen_tts import Qwen3TTSModel  # noqa: F401

            return True
        except Exception:  # noqa: BLE001
            return False

    def status(self) -> dict:
        return {
            "loaded_model": self._loaded_id,
            "loading": self._loading,
            "cached_prompts": len(self._prompt_cache),
            "last_error": self._last_error,
            "device": self._device_name(),
        }

    def _device_name(self) -> str:
        try:
            import torch

            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # noqa: BLE001
            pass
        return "cpu"

    def _device_dtype(self):
        import torch

        if torch.backends.mps.is_available():
            return "mps", torch.float32
        if torch.cuda.is_available():
            return "cuda:0", torch.bfloat16
        return "cpu", torch.float32

    def _load(self, model_id: str):
        if self._model is not None and self._loaded_id == model_id:
            return self._model
        from qwen_tts import Qwen3TTSModel

        self._loading = True
        self._last_error = None
        try:
            # Switching models invalidates prompt objects tied to the old weights.
            self._prompt_cache.clear()
            device, dtype = self._device_dtype()
            kwargs = {
                "device_map": device,
                "dtype": dtype,
            }
            if device == "mps":
                kwargs["attn_implementation"] = "sdpa"
            self._model = Qwen3TTSModel.from_pretrained(model_id, **kwargs)
            self._loaded_id = model_id
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            raise
        finally:
            self._loading = False

    def preload(self, model_id: str | None = None) -> dict:
        model_id = model_id or settings.qwen_model
        with self._lock:
            self._load(model_id)
        return self.status()

    def invalidate_voice(self, voice_key: str) -> None:
        self._prompt_cache.pop(voice_key, None)

    def _prompt_key(self, ref_audio: Path, ref_text: str, model_id: str) -> str:
        try:
            mtime = ref_audio.stat().st_mtime_ns
        except OSError:
            mtime = 0
        return f"{model_id}|{ref_audio}|{mtime}|{ref_text.strip()}"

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
        del adapter_path
        model_id = model_id or settings.qwen_model
        with self._lock:
            model = self._load(model_id)
            key = self._prompt_key(ref_audio, ref_text, model_id)
            prompt = self._prompt_cache.get(key)
            t0 = time.perf_counter()
            if prompt is None:
                if hasattr(model, "create_voice_clone_prompt"):
                    prompt = model.create_voice_clone_prompt(
                        ref_audio=str(ref_audio),
                        ref_text=ref_text,
                    )
                    self._prompt_cache[key] = prompt
                    wavs, sr = model.generate_voice_clone(
                        text=text,
                        language=language,
                        voice_clone_prompt=prompt,
                    )
                else:
                    wavs, sr = model.generate_voice_clone(
                        text=text,
                        language=language,
                        ref_audio=str(ref_audio),
                        ref_text=ref_text,
                    )
            else:
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=language,
                    voice_clone_prompt=prompt,
                )
            latency = time.perf_counter() - t0
            audio = np.asarray(wavs[0], dtype=np.float32)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, int(sr))
            duration = float(len(audio) / float(sr)) if sr else 0.0
            return SynthResult(
                path=out_path,
                sample_rate=int(sr),
                duration_s=duration,
                latency_s=latency,
                backend=self.name,
                model=model_id,
            )


backend = Qwen3TTSBackend()
