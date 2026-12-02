from __future__ import annotations

from server.backends.base import TTSBackend
from server.backends.cosyvoice import backend as cosyvoice
from server.backends.mlx_tts import backend as mlx_tts
from server.backends.qwen3_tts import backend as qwen3_tts
from server.backends.underkeel_tts import backend as underkeel_tts

BACKENDS: dict[str, TTSBackend] = {
    mlx_tts.name: mlx_tts,
    qwen3_tts.name: qwen3_tts,
    cosyvoice.name: cosyvoice,
    underkeel_tts.name: underkeel_tts,
}


def get_backend(name: str) -> TTSBackend:
    if name not in BACKENDS:
        raise KeyError(name)
    return BACKENDS[name]


def list_backends() -> list[dict]:
    rows = []
    for name, backend in BACKENDS.items():
        rows.append({"id": name, "available": backend.available()})
    return rows
