from __future__ import annotations

import sympy as sp

from server.math_creator.common import nz, pack_number, plain_expr
from server.math_creator.types import Generator, Step


def sample_minimum(rng, difficulty: int) -> dict:
    return {
        "a": abs(nz(rng, difficulty, limit=2 + difficulty // 2)),
        "b": nz(rng, difficulty, limit=4 + difficulty),
        "c": rng.randint(-6 - difficulty, 6 + difficulty),
    }


def solve_minimum(params: dict):
    a = sp.Integer(int(params["a"]))
    b = sp.Integer(int(params["b"]))
    c = sp.Integer(int(params["c"]))
    if a <= 0:
        raise ValueError("parabola does not open upward")
    x = sp.symbols("x")
    f = a * x**2 + b * x + c
    vertex = sp.simplify(-b / (2 * a))
    value = sp.simplify(f.subs(x, vertex))
    steps = [
        Step("Vertex", sp.latex(vertex), "The vertex of a parabola opening upward is at x = -b / (2a)."),
        Step("Minimum value", sp.latex(value), "Substitute the vertex back into f."),
    ]
    return pack_number(
        value,
        prompt=f"Find the global minimum value of f(x) = {plain_expr(f)}.",
        latex=sp.latex(f),
        steps=steps,
    )


def sample_directional(rng, difficulty: int) -> dict:
    limit = 2 + difficulty // 2
    return {
        "a": nz(rng, difficulty, limit=limit),
        "b": nz(rng, difficulty, limit=limit),
        "c": rng.randint(-limit, limit),
        "x0": rng.randint(-limit, limit),
        "y0": rng.randint(-limit, limit),
        "u": nz(rng, difficulty, limit=2),
        "v": nz(rng, difficulty, limit=2),
    }


def solve_directional(params: dict):
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    c = sp.Integer(params["c"])
    x0 = sp.Integer(params["x0"])
    y0 = sp.Integer(params["y0"])
    u = sp.Integer(params["u"])
    v = sp.Integer(params["v"])
    gx = sp.simplify(2 * a * x0 + c * y0)
    gy = sp.simplify(2 * b * y0 + c * x0)
    directional = sp.simplify(gx * u + gy * v)
    xs, ys = sp.symbols("x y")
    surface = plain_expr(a * xs**2 + b * ys**2 + c * xs * ys)
    steps = [
        Step(
            "Partial derivatives",
            rf"f_x={sp.latex(gx)},\ f_y={sp.latex(gy)}",
            "Differentiate f(x, y) = a x^2 + b y^2 + c xy and evaluate at the point.",
        ),
        Step(
            "Directional derivative",
            sp.latex(directional),
            "Dot the gradient with the direction vector. The vector is not normalized.",
        ),
    ]
    return pack_number(
        directional,
        prompt=(
            f"Let f(x, y) = {surface}. "
            f"Find the derivative at ({params['x0']}, {params['y0']}) in the direction of "
            f"({params['u']}, {params['v']}), without normalizing that vector."
        ),
        latex=sp.latex(directional),
        steps=steps,
    )


GENERATORS = [
    Generator(
        "optimization",
        "quadratic_minimum",
        "Quadratic minimum",
        "Global minimum of a parabola that opens upward.",
        sample_minimum,
        solve_minimum,
    ),
    Generator(
        "optimization",
        "directional_derivative",
        "Directional derivative",
        "Derivative of a quadratic form along an integer direction.",
        sample_directional,
        solve_directional,
    ),
]
