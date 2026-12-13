from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Step:
    title: str
    latex: str
    speak: str

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "latex": self.latex, "speak": self.speak}


@dataclass
class Solved:
    prompt: str
    latex: str
    answer: str
    answer_latex: str
    steps: list[Step]
    speakable: str
    value: str | None
    displays: list[dict[str, str]]


Sampler = Callable[[random.Random, int], dict[str, Any]]
Solver = Callable[[dict[str, Any]], Solved]


@dataclass(frozen=True)
class Generator:
    domain: str
    kind: str
    title: str
    blurb: str
    sample: Sampler
    solve: Solver
