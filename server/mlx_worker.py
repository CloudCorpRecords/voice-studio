#!/usr/bin/env python3
"""MLX worker for fast Qwen3-TTS inference and LoRA fine-tuning.

One-shot:
  .venv-mlx/bin/python -m server.mlx_worker infer|train|warm --json '{...}'

Persistent daemon (keeps models warm):
  .venv-mlx/bin/python -m server.mlx_worker serve
  stdin/stdout JSONL: {"id","cmd","payload"} → {"id","ok",...}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any


_CACHE: dict[str, Any] = {}
_ADAPTER_META: dict[str, str] = {}

# Library code (mlx-audio / mlx-tune / transformers) prints progress to stdout.
# Keep a private JSON channel on the real stdout and divert prints to stderr.
_JSON_OUT = sys.stdout
sys.stdout = sys.stderr


def _out(payload: dict) -> None:
    _JSON_OUT.write(json.dumps(payload) + "\n")
    _JSON_OUT.flush()


def _cache_key(model_id: str, adapter_path: str | None) -> str:
    return f"{model_id}::{adapter_path or ''}"


def _resolve_adapter_dir(adapter_path: str | None) -> Path | None:
    if not adapter_path:
        return None
    path = Path(adapter_path)
    if (path / "adapters.safetensors").exists():
        return path
    nested = path / "adapters"
    if (nested / "adapters.safetensors").exists():
        return nested
    if path.is_file() and path.name == "adapters.safetensors":
        return path.parent
    raise FileNotFoundError(f"adapters.safetensors not found under {adapter_path}")


def _load_clone_model(model_id: str, adapter_path: str | None = None):
    """Return an mlx-audio Qwen3 model, optionally with LoRA fused into talker."""
    key = _cache_key(model_id, adapter_path)
    if key in _CACHE:
        return _CACHE[key], 0.0

    t0 = time.perf_counter()
    if adapter_path:
        from mlx_tune import FastTTSModel

        adapter_dir = _resolve_adapter_dir(adapter_path)
        assert adapter_dir is not None
        cfg_path = adapter_dir / "adapter_config.json"
        lora_r, lora_alpha, targets = 16, 16, [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            lp = cfg.get("lora_parameters") or {}
            lora_r = int(lp.get("rank") or lora_r)
            lora_alpha = int(lp.get("alpha") or lora_alpha)
            if lp.get("keys"):
                targets = list(lp["keys"])

        wrapper, _tokenizer = FastTTSModel.from_pretrained(model_id, max_seq_length=2048)
        wrapper = FastTTSModel.get_peft_model(
            wrapper,
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=targets,
        )
        wrapper.load_adapter(str(adapter_dir))
        model = wrapper.full_model
        if model is None:
            raise RuntimeError("FastTTSModel.full_model missing — cannot clone with adapter")
        _ADAPTER_META[key] = str(adapter_dir)
    else:
        from mlx_audio.tts.utils import load_model

        model = load_model(model_id)

    load_s = time.perf_counter() - t0
    _CACHE[key] = model
    return model, load_s


def _drop_model(model_id: str | None = None, adapter_path: str | None = None) -> int:
    if model_id is None and adapter_path is None:
        n = len(_CACHE)
        _CACHE.clear()
        _ADAPTER_META.clear()
        return n
    key = _cache_key(model_id or "", adapter_path)
    dropped = 0
    if key in _CACHE:
        _CACHE.pop(key, None)
        _ADAPTER_META.pop(key, None)
        dropped += 1
    # Also drop base model so next warm reload is clean after train
    if model_id:
        base = _cache_key(model_id, None)
        if base in _CACHE:
            _CACHE.pop(base, None)
            dropped += 1
    return dropped


def cmd_infer(args: dict) -> dict:
    import numpy as np
    import soundfile as sf

    model_id = args["model_id"]
    text = args["text"]
    ref_audio = args["ref_audio"]
    ref_text = args["ref_text"]
    out_path = Path(args["out_path"])
    language = args.get("language") or "English"
    adapter_path = args.get("adapter_path")

    # LoRA-on-talker currently collapses clone generate to near-silence.
    # Keep adapters for training/export; clone path stays on the base MLX model.
    if adapter_path:
        adapter_path = None

    model, load_s = _load_clone_model(model_id, adapter_path)

    stream = bool(args.get("stream", True))
    streaming_interval = float(args.get("streaming_interval") or 0.4)
    t0 = time.perf_counter()
    ttfa = None
    chunks: list = []
    sr = int(getattr(model, "sample_rate", 24000) or 24000)
    for result in model.generate(
        text=text,
        ref_audio=ref_audio,
        ref_text=ref_text,
        lang_code=language,
        stream=stream,
        streaming_interval=streaming_interval,
    ):
        if ttfa is None:
            ttfa = time.perf_counter() - t0
        piece = np.array(result.audio, dtype=np.float32).reshape(-1)
        if piece.size:
            chunks.append(piece)
        sr = int(getattr(result, "sample_rate", None) or sr)
    latency = time.perf_counter() - t0
    if not chunks:
        raise RuntimeError("mlx generate returned no audio")
    audio = np.concatenate(chunks).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, sr)
    duration = float(len(audio) / sr) if sr else 0.0
    return {
        "ok": True,
        "path": str(out_path),
        "sample_rate": sr,
        "duration_s": duration,
        "latency_s": latency,
        "ttfa_s": ttfa,
        "load_s": load_s,
        "warm": load_s == 0.0,
        "stream": stream,
        "chunks": len(chunks),
        "adapter": False,
        "backend": "mlx",
        "model": model_id,
        "rtf": (latency / duration) if duration > 0 else 0.0,
    }


def cmd_warm(args: dict) -> dict:
    model_id = args["model_id"]
    adapter_path = args.get("adapter_path")
    _model, load_s = _load_clone_model(model_id, adapter_path)
    return {
        "ok": True,
        "model": model_id,
        "adapter": bool(adapter_path),
        "load_s": load_s,
        "cached": list(_CACHE.keys()),
    }


def cmd_train(args: dict) -> dict:
    """Fast LoRA SFT on Apple Silicon via mlx-tune."""
    from datasets import Audio, Dataset
    from mlx_tune import FastTTSModel, TTSDataCollator, TTSSFTConfig, TTSSFTTrainer

    model_id = args.get("model_id") or "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    clips = args["clips"]  # list[{path, text}]
    output_dir = Path(args["output_dir"])
    max_steps = int(args.get("max_steps") or 60)
    lr = float(args.get("learning_rate") or 2e-4)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in clips:
        rows.append({"audio": str(c["path"]), "text": c["text"]})
    if len(rows) < 1:
        raise RuntimeError("need at least one clip")

    ds = Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=24000))
    train_data = [ds[i] for i in range(len(ds))]

    t0 = time.perf_counter()
    model, tokenizer = FastTTSModel.from_pretrained(model_id, max_seq_length=2048)
    model = FastTTSModel.get_peft_model(
        model,
        r=int(args.get("lora_r") or 16),
        lora_alpha=int(args.get("lora_alpha") or 16),
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    collator = TTSDataCollator(
        model=model,
        tokenizer=tokenizer,
        text_column="text",
        audio_column="audio",
    )
    trainer = TTSSFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=collator,
        train_dataset=train_data,
        args=TTSSFTConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=int(args.get("grad_accum") or 4),
            learning_rate=lr,
            max_steps=max_steps,
            warmup_steps=max(1, max_steps // 10),
            logging_steps=1,
            weight_decay=0.01,
            train_on_completions=True,
        ),
    )
    result = trainer.train()
    elapsed = time.perf_counter() - t0
    metrics = getattr(result, "metrics", {}) or {}

    adapter_weights = output_dir / "adapters"
    meta = {
        "model_id": model_id,
        "max_steps": max_steps,
        "clips": len(rows),
        "train_loss": metrics.get("train_loss"),
        "elapsed_s": elapsed,
        "adapter_dir": str(output_dir),
        "adapter_weights": str(adapter_weights if adapter_weights.exists() else output_dir),
    }
    (output_dir / "voice_studio_train.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Drop stale warm models so next infer picks up new LoRA
    _drop_model(model_id=model_id)
    return {"ok": True, **meta}


def cmd_status(_args: dict | None = None) -> dict:
    return {
        "ok": True,
        "cached": list(_CACHE.keys()),
        "adapters": dict(_ADAPTER_META),
        "n_cached": len(_CACHE),
    }


def handle(cmd: str, payload: dict) -> dict:
    if cmd == "infer":
        return cmd_infer(payload)
    if cmd == "train":
        return cmd_train(payload)
    if cmd == "warm":
        return cmd_warm(payload)
    if cmd == "status":
        return cmd_status(payload)
    if cmd == "drop":
        n = _drop_model(payload.get("model_id"), payload.get("adapter_path"))
        return {"ok": True, "dropped": n}
    if cmd == "ping":
        return {"ok": True, "pong": True, **cmd_status()}
    raise ValueError(f"unknown cmd {cmd}")


def serve() -> int:
    _out({"ok": True, "event": "ready", "backend": "mlx"})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd") or req.get("command")
            payload = req.get("payload") or {}
            if cmd in ("quit", "exit"):
                _out({"id": req_id, "ok": True, "event": "bye"})
                return 0
            result = handle(cmd, payload)
            result["id"] = req_id
            _out(result)
        except Exception as exc:  # noqa: BLE001
            _out(
                {
                    "id": req_id,
                    "ok": False,
                    "error": str(exc),
                    "trace": traceback.format_exc()[-2000:],
                }
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["infer", "train", "warm", "status", "serve"])
    parser.add_argument("--json", default="{}")
    ns = parser.parse_args()
    if ns.command == "serve":
        return serve()
    args = json.loads(ns.json)
    try:
        _out(handle(ns.command, args))
        return 0
    except Exception as exc:  # noqa: BLE001
        _out({"ok": False, "error": str(exc), "trace": traceback.format_exc()[-2000:]})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
