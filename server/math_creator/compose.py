from __future__ import annotations

import sympy as sp

from server.math_creator.common import finite_number, pack_number, pack_text
from server.math_creator.types import Solved, Step


def op_sentence(op: dict) -> str:
    name = op["op"]
    if name == "square":
        return "Square that result."
    if name == "cube":
        return "Cube that result."
    if name == "double":
        return "Double that result."
    if name == "half":
        return "Halve that result."
    if name == "negate":
        return "Negate that result."
    if name == "abs":
        return "Take the absolute value of that result."
    if name == "add":
        k = int(op["k"])
        if k >= 0:
            return f"Add {k} to that result."
        return f"Subtract {-k} from that result."
    if name == "multiply":
        return f"Multiply that result by {int(op['k'])}."
    if name == "subtract_from":
        return f"Subtract that result from {int(op['k'])}."
    if name == "reciprocal":
        return "Take the reciprocal of that result."
    raise ValueError(f"unknown transform {name}")


def apply_op(expr: sp.Expr, op: dict) -> sp.Expr:
    name = op["op"]
    if name == "square":
        return expr**2
    if name == "cube":
        return expr**3
    if name == "double":
        return expr * 2
    if name == "half":
        return expr / 2
    if name == "negate":
        return -expr
    if name == "abs":
        return sp.Abs(expr)
    if name == "add":
        return expr + sp.Integer(int(op["k"]))
    if name == "multiply":
        return expr * sp.Integer(int(op["k"]))
    if name == "subtract_from":
        return sp.Integer(int(op["k"])) - expr
    if name == "reciprocal":
        if expr == 0:
            raise ValueError("reciprocal of zero")
        return 1 / expr
    raise ValueError(f"unknown transform {name}")


def sample_ops(rng, value: str, depth: int) -> list[dict]:
    expr = finite_number(sp.sympify(value))
    ops: list[dict] = []
    used_reciprocal = False
    for _ in range(depth - 1):
        choices = ["square", "double", "negate", "add", "add", "multiply", "subtract_from", "abs"]
        if expr.is_integer or (getattr(expr, "is_rational", False) and expr.q == 1):
            # Prefer cube/half when the current value stays tidy.
            choices.extend(["cube", "half"])
        if not used_reciprocal and expr != 0:
            choices.append("reciprocal")
        name = rng.choice(choices)
        if name == "add":
            k = rng.randint(-8, 8)
            if k == 0:
                k = 3
            expr = finite_number(expr + k)
            ops.append({"op": "add", "k": k})
        elif name == "multiply":
            k = rng.choice([-3, -2, 2, 3, 4, 5])
            expr = finite_number(expr * k)
            ops.append({"op": "multiply", "k": k})
        elif name == "subtract_from":
            k = rng.randint(-6, 12)
            expr = finite_number(k - expr)
            ops.append({"op": "subtract_from", "k": k})
        elif name == "reciprocal":
            expr = finite_number(1 / expr)
            used_reciprocal = True
            ops.append({"op": "reciprocal"})
        elif name == "square":
            expr = finite_number(expr**2)
            ops.append({"op": "square"})
        elif name == "cube":
            expr = finite_number(expr**3)
            ops.append({"op": "cube"})
        elif name == "double":
            expr = finite_number(expr * 2)
            ops.append({"op": "double"})
        elif name == "half":
            expr = finite_number(expr / 2)
            ops.append({"op": "half"})
        elif name == "negate":
            expr = finite_number(-expr)
            ops.append({"op": "negate"})
        elif name == "abs":
            expr = finite_number(sp.Abs(expr))
            ops.append({"op": "abs"})
        else:
            raise ValueError(name)
    return ops


def solve_composition(base: Solved, ops: list[dict]) -> Solved:
    if base.value is None:
        raise ValueError("composition requires a numeric result")
    expr = finite_number(sp.sympify(base.value))
    steps = list(base.steps)
    sentences: list[str] = []
    for op in ops:
        expr = finite_number(apply_op(expr, op))
        sentence = op_sentence(op)
        sentences.append(sentence)
        steps.append(Step("Transform", sp.latex(expr), sentence))
    prompt = base.prompt if not sentences else f"{base.prompt} {' '.join(sentences)}"
    return pack_number(expr, prompt=prompt, latex=base.latex, steps=steps)


def solve_multipart(parts: list[tuple[str, Solved]]) -> Solved:
    prompt = " ".join(f"Part {label}. {solved.prompt}" for label, solved in parts)
    answer = " | ".join(f"{label}: {solved.answer}" for label, solved in parts)
    answer_latex = r" \qquad ".join(
        rf"\text{{{label}}}: {solved.answer_latex}" for label, solved in parts
    )
    steps: list[Step] = []
    for label, solved in parts:
        for step in solved.steps:
            steps.append(Step(f"{label}. {step.title}", step.latex, step.speak))
    displays = [{"label": label, "latex": solved.latex} for label, solved in parts]
    return pack_text(
        prompt=prompt,
        latex=parts[0][1].latex,
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        value=None,
        displays=displays,
    )


def solve_bridge(first: Solved, second: Solved, bridge: dict) -> Solved:
    """Use the numeric answer of the first problem inside a follow-up transform of the second."""
    if first.value is None or second.value is None:
        raise ValueError("bridge needs numeric answers")
    left = finite_number(sp.sympify(first.value))
    right = finite_number(sp.sympify(second.value))
    mode = bridge["mode"]
    if mode == "sum":
        value = finite_number(left + right)
        speak = "Add the two answers."
        latex = sp.latex(left + right)
    elif mode == "product":
        value = finite_number(left * right)
        speak = "Multiply the two answers."
        latex = sp.latex(left * right)
    elif mode == "difference":
        value = finite_number(left - right)
        speak = "Subtract the second answer from the first."
        latex = sp.latex(left - right)
    elif mode == "ratio":
        if right == 0:
            raise ValueError("bridge ratio by zero")
        value = finite_number(left / right)
        speak = "Divide the first answer by the second."
        latex = sp.latex(left / right)
    else:
        raise ValueError(mode)
    steps = list(first.steps) + list(second.steps)
    steps.append(Step("Bridge", latex, speak))
    prompt = (
        f"Part A. {first.prompt} Part B. {second.prompt} "
        f"Finally, {speak[:-1].lower()} and report that final value."
    )
    return pack_number(
        value,
        prompt=prompt,
        latex=first.latex,
        steps=steps,
    )
