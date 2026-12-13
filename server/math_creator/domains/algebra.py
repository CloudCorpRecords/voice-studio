from __future__ import annotations

import sympy as sp

from server.math_creator.common import band, linear_phrase, nz, pack_number, pack_text, plain_expr, poly_expr
from server.math_creator.types import Generator, Step


def sample_linear(rng, difficulty: int) -> dict:
    return {
        "a": nz(rng, difficulty, limit=max(2, band(difficulty) // 2)),
        "b": rng.randint(-band(difficulty), band(difficulty)),
        "c": rng.randint(-band(difficulty), band(difficulty)),
    }


def solve_linear(params: dict):
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    c = sp.Integer(params["c"])
    x = sp.symbols("x")
    equation = sp.Eq(a * x + b, c)
    value = sp.Rational(c - b, a)
    steps = [
        Step("Write the equation", sp.latex(equation), "Start from the linear equation."),
        Step(
            "Isolate the variable term",
            sp.latex(sp.Eq(a * x, c - b)),
            f"Move the constant term to the right side, leaving {c - b}.",
        ),
        Step("Divide by the coefficient", sp.latex(value), f"Divide by {a}."),
    ]
    phrase = linear_phrase(int(a), int(b), int(c))
    return pack_number(
        value,
        prompt=f"Solve for x: {phrase}.",
        latex=sp.latex(equation),
        steps=steps,
    )


def sample_quadratic(rng, difficulty: int) -> dict:
    span = band(difficulty)
    return {
        "a": nz(rng, difficulty, limit=3 if difficulty < 4 else 5),
        "r1": rng.randint(-span, span),
        "r2": rng.randint(-span, span),
    }


def solve_quadratic(params: dict):
    a = sp.Integer(params["a"])
    r1 = sp.Integer(params["r1"])
    r2 = sp.Integer(params["r2"])
    b = -a * (r1 + r2)
    c = a * r1 * r2
    x = sp.symbols("x")
    poly = sp.expand(a * (x - r1) * (x - r2))
    equation = sp.Eq(poly, 0)
    roots = sorted((r1, r2), key=int)
    answer = ", ".join(sp.sstr(root) for root in roots)
    answer_latex = ", ".join(sp.latex(root) for root in roots)
    disc = sp.simplify(b**2 - 4 * a * c)
    steps = [
        Step("Expand the quadratic", sp.latex(equation), "Write the equation in standard form."),
        Step("Discriminant", sp.latex(disc), "Compute b squared minus 4ac."),
        Step(
            "Roots",
            answer_latex,
            "The constructed roots satisfy the equation. List them with multiplicity.",
        ),
    ]
    return pack_text(
        prompt=(
            "Find all real solutions, listed with multiplicity, of "
            f"{plain_expr(poly)} = 0."
        ),
        latex=sp.latex(equation),
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        value=None,
    )


def sample_system(rng, difficulty: int) -> dict:
    span = band(difficulty)
    for _ in range(50):
        x_val = rng.randint(-span, span)
        y_val = rng.randint(-span, span)
        a1 = nz(rng, difficulty, limit=6)
        b1 = nz(rng, difficulty, limit=6)
        a2 = nz(rng, difficulty, limit=6)
        b2 = nz(rng, difficulty, limit=6)
        if a1 * b2 - a2 * b1 == 0:
            continue
        return {
            "a1": a1,
            "b1": b1,
            "c1": a1 * x_val + b1 * y_val,
            "a2": a2,
            "b2": b2,
            "c2": a2 * x_val + b2 * y_val,
        }
    return {"a1": 1, "b1": 1, "c1": 3, "a2": 1, "b2": -1, "c2": 1}


def solve_system(params: dict):
    a1 = sp.Integer(params["a1"])
    b1 = sp.Integer(params["b1"])
    c1 = sp.Integer(params["c1"])
    a2 = sp.Integer(params["a2"])
    b2 = sp.Integer(params["b2"])
    c2 = sp.Integer(params["c2"])
    det = a1 * b2 - a2 * b1
    if det == 0:
        raise ValueError("singular system")
    x_val = sp.Rational(c1 * b2 - c2 * b1, det)
    y_val = sp.Rational(a1 * c2 - a2 * c1, det)
    x, y = sp.symbols("x y")
    eq1 = sp.Eq(a1 * x + b1 * y, c1)
    eq2 = sp.Eq(a2 * x + b2 * y, c2)
    first = f"{plain_expr(a1 * x + b1 * y)} = {c1}"
    second = f"{plain_expr(a2 * x + b2 * y)} = {c2}"
    answer = f"({sp.sstr(x_val)}, {sp.sstr(y_val)})"
    answer_latex = rf"\left({sp.latex(x_val)}, {sp.latex(y_val)}\right)"
    steps = [
        Step("Determinant", sp.latex(det), "The coefficient determinant is nonzero, so there is one solution."),
        Step("Cramer's rule for x", sp.latex(x_val), "Replace the x column with the constants and divide by the determinant."),
        Step("Cramer's rule for y", sp.latex(y_val), "Replace the y column with the constants and divide by the determinant."),
    ]
    return pack_text(
        prompt=f"Solve the system {first} and {second}.",
        latex=sp.latex(eq1) + r" \\ " + sp.latex(eq2),
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        value=None,
        displays=[
            {"label": "1", "latex": sp.latex(eq1)},
            {"label": "2", "latex": sp.latex(eq2)},
        ],
    )


def sample_evaluate(rng, difficulty: int) -> dict:
    degree = 2 if difficulty < 3 else 3
    coeffs = [rng.randint(-band(difficulty), band(difficulty)) for _ in range(degree)]
    coeffs.append(nz(rng, difficulty, limit=4))
    return {"coeffs": coeffs, "x0": rng.randint(-band(difficulty) // 2, band(difficulty) // 2)}


def solve_evaluate(params: dict):
    x, expr = poly_expr([int(c) for c in params["coeffs"]])
    x0 = sp.Integer(params["x0"])
    value = expr.subs(x, x0)
    steps = [
        Step("Polynomial", sp.latex(expr), "Read the polynomial."),
        Step("Substitute", sp.latex(sp.Eq(x, x0)), f"Replace x with {x0}."),
        Step("Evaluate", sp.latex(sp.simplify(value)), "Simplify the arithmetic."),
    ]
    return pack_number(
        value,
        prompt=f"Evaluate {plain_expr(expr)} at x = {x0}.",
        latex=sp.latex(expr.subs(x, x0)),
        steps=steps,
    )


GENERATORS = [
    Generator("algebra", "linear_equation", "Linear equation", "Solve ax + b = c exactly.", sample_linear, solve_linear),
    Generator("algebra", "quadratic_equation", "Quadratic roots", "Integer-root quadratics, listed with multiplicity.", sample_quadratic, solve_quadratic),
    Generator("algebra", "system_2x2", "2×2 linear system", "Unique systems solved by Cramer's rule.", sample_system, solve_system),
    Generator("algebra", "evaluate_polynomial", "Polynomial value", "Exact substitution into a polynomial.", sample_evaluate, solve_evaluate),
]
