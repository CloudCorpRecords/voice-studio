from __future__ import annotations

import sympy as sp

from server.math_creator.common import nz, pack_number, pack_text
from server.math_creator.types import Generator, Step


def sample_modulus(rng, difficulty: int) -> dict:
    limit = 2 + difficulty
    return {"a": nz(rng, difficulty, limit=limit), "b": rng.randint(-limit, limit)}


def solve_modulus(params: dict):
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    value = sp.sqrt(a**2 + b**2)
    steps = [
        Step("Squared modulus", sp.latex(a**2 + b**2), "Add the squares of the real and imaginary parts."),
        Step("Modulus", sp.latex(value), "Take the nonnegative square root."),
    ]
    return pack_number(
        value,
        prompt=f"Find the modulus of the complex number {params['a']} + {params['b']}i.",
        latex=rf"\left|{params['a']}+{params['b']}i\right|",
        steps=steps,
    )


def sample_product(rng, difficulty: int) -> dict:
    limit = 2 + difficulty // 2
    return {
        "a": nz(rng, difficulty, limit=limit),
        "b": rng.randint(-limit, limit),
        "c": nz(rng, difficulty, limit=limit),
        "d": rng.randint(-limit, limit),
    }


def solve_product(params: dict):
    a, b, c, d = (sp.Integer(params[k]) for k in ("a", "b", "c", "d"))
    real = sp.simplify(a * c - b * d)
    imag = sp.simplify(a * d + b * c)
    answer = f"{sp.sstr(real)} + {sp.sstr(imag)}i"
    answer_latex = sp.latex(real + imag * sp.I)
    steps = [
        Step("Real part", sp.latex(real), "ac − bd."),
        Step("Imaginary part", sp.latex(imag), "ad + bc."),
    ]
    return pack_text(
        prompt=(
            f"Multiply ({params['a']} + {params['b']}i) by ({params['c']} + {params['d']}i). "
            "Give the product in a + bi form."
        ),
        latex=answer_latex,
        answer=answer,
        answer_latex=answer_latex,
        steps=steps,
        value=None,
    )


def sample_conjugate_product(rng, difficulty: int) -> dict:
    limit = 2 + difficulty
    return {"a": nz(rng, difficulty, limit=limit), "b": nz(rng, difficulty, limit=limit)}


def solve_conjugate_product(params: dict):
    a = sp.Integer(params["a"])
    b = sp.Integer(params["b"])
    value = a**2 + b**2
    steps = [
        Step(
            "z times conjugate",
            sp.latex(value),
            "For z = a + bi, z times its conjugate is a squared plus b squared.",
        ),
    ]
    return pack_number(
        value,
        prompt=f"Let z = {params['a']} + {params['b']}i. Compute z times its conjugate.",
        latex=rf"z\overline{{z}}",
        steps=steps,
    )


GENERATORS = [
    Generator("complex", "modulus", "Complex modulus", "Exact |a + bi|.", sample_modulus, solve_modulus),
    Generator("complex", "complex_product", "Complex product", "Multiply two Gaussian integers.", sample_product, solve_product),
    Generator("complex", "conjugate_product", "Conjugate product", "z times its conjugate.", sample_conjugate_product, solve_conjugate_product),
]
