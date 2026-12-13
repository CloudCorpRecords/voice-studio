from __future__ import annotations

import random

import sympy as sp

from server.math_creator.types import Solved, Step


def band(difficulty: int) -> int:
    table = {1: 5, 2: 8, 3: 12, 4: 18, 5: 28}
    if difficulty not in table:
        raise ValueError(f"difficulty must be 1..5, got {difficulty}")
    return table[difficulty]


def nz(rng: random.Random, difficulty: int, *, limit: int | None = None) -> int:
    hi = band(difficulty) if limit is None else limit
    for _ in range(40):
        value = rng.randint(-hi, hi)
        if value != 0:
            return value
    return 1


def pos(rng: random.Random, difficulty: int, *, lo: int = 1, hi: int | None = None) -> int:
    top = band(difficulty) if hi is None else hi
    if top < lo:
        top = lo
    return rng.randint(lo, top)


def poly_expr(coeffs: list[int]) -> tuple[sp.Symbol, sp.Expr]:
    x = sp.symbols("x")
    expr: sp.Expr = sp.Integer(0)
    for power, coeff in enumerate(coeffs):
        expr += sp.Integer(coeff) * x**power
    return x, sp.expand(expr)


def finite_number(expr: sp.Expr) -> sp.Expr:
    simplified = sp.simplify(expr)
    if not simplified.is_number:
        raise ValueError("expected a numeric answer")
    if simplified.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ValueError("non-finite answer")
    return simplified


def speakable_script(prompt: str, answer: str, steps: list[Step]) -> str:
    chunks = [prompt.strip()]
    useful = [step.speak.strip() for step in steps if step.speak.strip()]
    # Keep the narration short enough for TTS while still teaching the path.
    for speak in useful[:4]:
        if speak not in chunks[-1]:
            chunks.append(speak)
    chunks.append(f"The final answer is {answer}.")
    return " ".join(chunks)


def pack_number(expr: sp.Expr, *, prompt: str, latex: str, steps: list[Step]) -> Solved:
    simplified = finite_number(expr)
    answer = sp.sstr(simplified)
    return Solved(
        prompt=prompt,
        latex=latex,
        answer=answer,
        answer_latex=sp.latex(simplified),
        steps=steps,
        speakable=speakable_script(prompt, answer, steps),
        value=answer,
        displays=[{"label": "", "latex": latex}],
    )


def pack_symbolic(
    expr: sp.Expr,
    *,
    prompt: str,
    latex: str,
    steps: list[Step],
) -> Solved:
    simplified = sp.simplify(sp.expand(expr))
    answer = sp.sstr(simplified)
    value = answer if getattr(simplified, "is_number", False) else None
    return Solved(
        prompt=prompt,
        latex=latex,
        answer=answer,
        answer_latex=sp.latex(simplified),
        steps=steps,
        speakable=speakable_script(prompt, answer, steps),
        value=value,
        displays=[{"label": "", "latex": latex}],
    )


def pack_text(
    *,
    prompt: str,
    latex: str,
    answer: str,
    answer_latex: str,
    steps: list[Step],
    value: str | None = None,
    displays: list[dict[str, str]] | None = None,
) -> Solved:
    return Solved(
        prompt=prompt,
        latex=latex,
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        speakable=speakable_script(prompt, answer, steps),
        value=value,
        displays=displays or [{"label": "", "latex": latex}],
    )


def plain_expr(expr: sp.Expr) -> str:
    text = sp.sstr(sp.expand(expr))
    return text.replace("**", "^").replace("*", "")


def matrix_phrase(rows: list[list[int]]) -> str:
    rendered = ["(" + ", ".join(str(entry) for entry in row) + ")" for row in rows]
    return "rows " + " and ".join(rendered)


def linear_phrase(a: int, b: int, c: int, var: str = "x") -> str:
    if a == 1:
        lead = var
    elif a == -1:
        lead = f"-{var}"
    else:
        lead = f"{a}{var}"
    if b == 0:
        return f"{lead} = {c}"
    if b > 0:
        return f"{lead} + {b} = {c}"
    return f"{lead} - {-b} = {c}"
