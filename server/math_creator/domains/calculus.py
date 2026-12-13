from __future__ import annotations

import sympy as sp

from server.math_creator.common import band, nz, pack_number, pack_symbolic, plain_expr, poly_expr, pos
from server.math_creator.types import Generator, Step


def sample_derivative(rng, difficulty: int) -> dict:
    degree = 2 + min(3, difficulty // 2)
    coeffs = [rng.randint(-band(difficulty), band(difficulty)) for _ in range(degree)]
    coeffs.append(nz(rng, difficulty, limit=5))
    return {"coeffs": coeffs}


def solve_derivative(params: dict):
    x, expr = poly_expr([int(c) for c in params["coeffs"]])
    deriv = sp.diff(expr, x)
    steps = [
        Step("Function", sp.latex(expr), "Differentiate term by term."),
        Step("Derivative", sp.latex(sp.simplify(deriv)), "The power rule lowers each exponent by one."),
    ]
    return pack_symbolic(
        deriv,
        prompt=f"Differentiate {plain_expr(expr)} with respect to x.",
        latex=sp.latex(deriv),
        steps=steps,
    )


def sample_integral(rng, difficulty: int) -> dict:
    degree = 1 + min(3, (difficulty + 1) // 2)
    coeffs = [rng.randint(-4, 4) for _ in range(degree)]
    coeffs.append(nz(rng, difficulty, limit=3))
    lo = rng.randint(-3, 1)
    hi = lo + pos(rng, difficulty, lo=1, hi=2 + difficulty // 2)
    return {"coeffs": coeffs, "lo": lo, "hi": hi}


def solve_integral(params: dict):
    x, expr = poly_expr([int(c) for c in params["coeffs"]])
    lo = sp.Integer(params["lo"])
    hi = sp.Integer(params["hi"])
    antideriv = sp.integrate(expr, x)
    value = antideriv.subs(x, hi) - antideriv.subs(x, lo)
    steps = [
        Step("Integrand", sp.latex(expr), "Find an antiderivative of the polynomial."),
        Step("Antiderivative", sp.latex(antideriv), "Integrate term by term."),
        Step(
            "Fundamental theorem",
            sp.latex(sp.simplify(value)),
            f"Evaluate from {lo} to {hi}.",
        ),
    ]
    return pack_number(
        value,
        prompt=f"Compute the definite integral of {plain_expr(expr)} from {lo} to {hi}.",
        latex=sp.latex(sp.Integral(expr, (x, lo, hi))),
        steps=steps,
    )


def sample_product(rng, difficulty: int) -> dict:
    return {
        "a": nz(rng, difficulty, limit=4),
        "b": rng.randint(-band(difficulty), band(difficulty)),
        "trig": rng.choice(["sin", "cos"]),
    }


def solve_product(params: dict):
    x = sp.symbols("x")
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    u = a * x + b
    if params["trig"] == "sin":
        v: sp.Expr = sp.sin(x)
        v_diff: sp.Expr = sp.cos(x)
    elif params["trig"] == "cos":
        v = sp.cos(x)
        v_diff = -sp.sin(x)
    else:
        raise ValueError(params["trig"])
    deriv = sp.simplify(sp.diff(u * v, x))
    steps = [
        Step("Factors", sp.latex(u) + r"\cdot " + sp.latex(v), "Use the product rule on the two factors."),
        Step("Derivatives of the factors", sp.latex(a) + r",\ " + sp.latex(v_diff), "Differentiate each factor."),
        Step("Product rule", sp.latex(deriv), "Add u-prime v and u v-prime."),
    ]
    return pack_symbolic(
        deriv,
        prompt=f"Differentiate ({plain_expr(u)}) {params['trig']}(x) with respect to x.",
        latex=sp.latex(deriv),
        steps=steps,
    )


def sample_critical_sum(rng, difficulty: int) -> dict:
    return {
        "a": nz(rng, difficulty, limit=3),
        "b": nz(rng, difficulty, limit=6),
        "c": rng.randint(-band(difficulty), band(difficulty)),
        "d": rng.randint(-band(difficulty), band(difficulty)),
    }


def solve_critical_sum(params: dict):
    x = sp.symbols("x")
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    c = sp.Integer(params["c"])
    d = sp.Integer(params["d"])
    f = a * x**3 + b * x**2 + c * x + d
    deriv = sp.diff(f, x)
    # Sum of critical points of the cubic is the sum of roots of f' = 3ax^2 + 2bx + c.
    total = sp.simplify(sp.Rational(-2 * b, 3 * a))
    steps = [
        Step("Derivative", sp.latex(sp.Eq(deriv, 0)), "Critical points satisfy f-prime equals zero."),
        Step(
            "Vieta",
            sp.latex(total),
            "For 3a x squared + 2b x + c, the sum of the roots is -2b over 3a.",
        ),
    ]
    return pack_number(
        total,
        prompt=(
            f"Let f(x) = {plain_expr(f)}. "
            "Find the sum of the critical points, counted with multiplicity."
        ),
        latex=sp.latex(deriv),
        steps=steps,
    )


GENERATORS = [
    Generator("calculus", "polynomial_derivative", "Polynomial derivative", "Term-by-term derivatives.", sample_derivative, solve_derivative),
    Generator("calculus", "definite_integral", "Definite integral", "Polynomial integrals via the fundamental theorem.", sample_integral, solve_integral),
    Generator("calculus", "product_rule", "Product rule", "Linear factor times sine or cosine.", sample_product, solve_product),
    Generator("calculus", "critical_sum", "Sum of critical points", "Vieta on the derivative of a cubic.", sample_critical_sum, solve_critical_sum),
]
