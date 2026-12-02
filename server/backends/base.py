from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SynthResult:
    path: Path
    sample_rate: int
    duration_s: float
    latency_s: float
    backend: str
    model: str
    ttfa_s: float | None = None

    @property
    def rtf(self) -> float:
        if self.duration_s <= 0:
            return 0.0
        return self.latency_s / self.duration_s


class TTSBackend(ABC):
    name: str

    @abstractmethod
    def available(self) -> bool:
        ...

    @abstractmethod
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
        ...