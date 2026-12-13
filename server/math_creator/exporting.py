from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any


def safe_id(raw: str) -> str:
    if re.fullmatch(r"math-\d+-\d+", raw or ""):
        return raw
    return f"math-{uuid.uuid4().hex[:12]}"


def _tex_text(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def write_pack(problem: dict[str, Any], root: Path) -> dict[str, Any]:
    problem_id = safe_id(str(problem.get("id", "")))
    folder = root / "math" / problem_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "problem.json").write_text(json.dumps(problem, indent=2), encoding="utf-8")
    (folder / "speak.txt").write_text(str(problem.get("speakable", "")).strip() + "\n", encoding="utf-8")
    extract = problem.get("extract")
    files = ["problem.json", "problem.tex", "speak.txt"]
    if extract:
        (folder / "extract.json").write_text(json.dumps(extract, indent=2), encoding="utf-8")
        files.append("extract.json")
    displays = problem.get("displays") or [{"label": "", "latex": problem.get("latex", "")}]
    math_blocks = []
    for block in displays:
        label = str(block.get("label") or "")
        body = str(block.get("latex") or "")
        if label:
            math_blocks.append(rf"\paragraph{{{_tex_text(label)}}}")
        math_blocks.append(r"\[" + "\n" + body + "\n" + r"\]")
    steps = []
    for step in problem.get("steps") or []:
        steps.append(rf"\item {_tex_text(str(step.get('speak', '')))}")
        latex = str(step.get("latex") or "")
        if latex:
            steps.append(r"\[" + "\n" + latex + "\n" + r"\]")
    tex = "\n".join(
        [
            r"\documentclass{article}",
            r"\usepackage{amsmath,amssymb}",
            r"\begin{document}",
            rf"\section*{{{_tex_text(str(problem.get('title', 'Problem')))}}}",
            _tex_text(str(problem.get("prompt", ""))),
            "",
            *math_blocks,
            r"\paragraph{Answer}",
            r"\[" + "\n" + str(problem.get("answer_latex", "")) + "\n" + r"\]",
            r"\paragraph{Steps}",
            r"\begin{enumerate}",
            *steps,
            r"\end{enumerate}",
            r"\end{document}",
            "",
        ]
    )
    (folder / "problem.tex").write_text(tex, encoding="utf-8")
    return {
        "id": problem_id,
        "dir": str(folder),
        "files": files,
    }
