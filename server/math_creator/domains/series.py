from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number, pos
from server.math_creator.types import Generator, Step


def sample_arith_sum(rng, difficulty: int) -> dict:
    return {
        "a": rng.randint(-8 - difficulty, 8 + difficulty),
        "d": rng.randint(1, 2 + difficulty),
        "n": rng.randint(4, 6 + difficulty),
    }


def solve_arith_sum(params: dict):
    a = sp.Integer(params["a"])
    d = sp.Integer(params["d"])
    n = sp.Integer(params["n"])
    value = sp.simplify(n * (2 * a + (n - 1) * d) / 2)
    steps = [
        Step(
            "Closed form",
            sp.latex(value),
            f"The sum of the first {params['n']} terms is n times (2a + (n − 1)d) over 2.",
        ),
    ]
    return pack_number(
        value,
        prompt=(
            f"An arithmetic series starts at {params['a']} with common difference {params['d']}. "
            f"Find the sum of the first {params['n']} terms."
        ),
        latex=rf"S_{{{params['n']}}}",
        steps=steps,
    )


def sample_geom_sum(rng, difficulty: int) -> dict:
    ratios = [
        {"rn": 2, "rd": 1},
        {"rn": 3, "rd": 1},
        {"rn": -2, "rd": 1},
        {"rn": -3, "rd": 1},
        {"rn": 1, "rd": 2},
        {"rn": 1, "rd": 3},
        {"rn": 2, "rd": 3},
    ]
    ratio = rng.choice(ratios)
    return {
        "a": pos(rng, difficulty, lo=1, hi=4 + difficulty // 2),
        "rn": ratio["rn"],
        "rd": ratio["rd"],
        "n": rng.randint(3, 4 + difficulty // 2),
    }


def solve_geom_sum(params: dict):
    a = sp.Integer(params["a"])
    r = sp.Rational(int(params["rn"]), int(params["rd"]))
    n = sp.Integer(params["n"])
    if r == 1:
        value = a * n
    else:
        value = sp.simplify(a * (1 - r**n) / (1 - r))
    steps = [
        Step(
            "Geometric sum",
            sp.latex(value),
            "Use a (1 − r to the n) / (1 − r) when r is not 1.",
        ),
    ]
    return pack_number(
        value,
        prompt=(
            f"A geometric series starts at {params['a']} with common ratio {sp.sstr(r)}. "
            f"Find the sum of the first {params['n']} terms."
        ),
        latex=rf"S_{{{params['n']}}}",
        steps=steps,
    )


def sample_partial_harmonic(rng, difficulty: int) -> dict:
    # Sum of 1/k from 1 to n as an exact rational via harmonic difference of telescoping 1/(k(k+1)) style
    # Use telescoping 1/(k(k+1)) = 1/k - 1/(k+1)
    return {"n": rng.randint(3, 5 + difficulty)}


def solve_partial_harmonic(params: dict):
    n = int(params["n"])
    value = sp.simplify(1 - sp.Rational(1, n + 1))
    steps = [
        Step(
            "Telescoping",
            rf"\sum_{{k=1}}^{{{n}}} \frac{{1}}{{k(k+1)}}",
            "Write each term as 1/k − 1/(k+1).",
        ),
        Step("Collapse", sp.latex(value), "Most terms cancel, leaving 1 − 1/(n+1)."),
    ]
    return pack_number(
        value,
        prompt=f"Evaluate the sum from k = 1 to {n} of 1/(k(k+1)).",
        latex=rf"\sum_{{k=1}}^{{{n}}}\frac{{1}}{{k(k+1)}}",
        steps=steps,
    )


GENERATORS = [
    Generator("series", "arith_sum", "Arithmetic sum", "Closed form for the sum of an arithmetic progression.", sample_arith_sum, solve_arith_sum),
    Generator("series", "geom_sum", "Geometric sum", "Closed form for a finite geometric series.", sample_geom_sum, solve_geom_sum),
    Generator("series", "telescoping", "Telescoping sum", "Exact sum of 1/(k(k+1)).", sample_partial_harmonic, solve_partial_harmonic),
]
