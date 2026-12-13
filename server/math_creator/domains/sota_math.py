"""Problem generators for SOTA algorithmic math (attention, NIAH, MIPS, info)."""
from __future__ import annotations

import sympy as sp

from server.math_creator.common import nz, pack_number, pack_text
from server.math_creator.sota import (
    attention_entropy,
    attention_scores,
    kl_discrete,
    mips,
    rope_rotate,
    softmax_temperature,
)
from server.math_creator.types import Generator, Step


def sample_attn_weights(rng, difficulty: int) -> dict:
    d = 2 if difficulty < 4 else 3
    n = 2 if difficulty < 3 else 3
    limit = 1 + difficulty // 2
    q = [rng.randint(-limit, limit) for _ in range(d)]
    if all(v == 0 for v in q):
        q[0] = 1
    keys = [[rng.randint(-limit, limit) for _ in range(d)] for _ in range(n)]
    return {"q": q, "K": keys, "d": d}


def solve_attn_weights(params: dict):
    result = attention_scores({"q": params["q"], "K": params["K"], "d": params["d"]})
    weights = [sp.sympify(w) for w in result["weights_value"]]
    answer = sp.sstr(sp.Matrix(weights))
    steps = [
        Step("Scaled scores", sp.latex(sp.Matrix([sp.sympify(s["sstr"]) for s in result["scores"]])), "Compute QKᵀ/√d."),
        Step("Softmax", sp.latex(sp.Matrix(weights)), "Exponentiate and normalize."),
    ]
    return pack_text(
        prompt=f"Compute the softmax attention weights for q={params['q']} against keys {params['K']} with d={params['d']}.",
        latex=sp.latex(sp.Matrix(weights)),
        answer=answer,
        answer_latex=sp.latex(sp.Matrix(weights)),
        steps=steps,
        value=None,
    )


def sample_entropy_uniform(rng, difficulty: int) -> dict:
    n = 2 + (difficulty // 2)
    del rng
    return {"n": n}


def solve_entropy_uniform(params: dict):
    n = int(params["n"])
    result = attention_entropy({"p": [1] * n})
    value = sp.sympify(result["value"])
    steps = [
        Step("Uniform row", rf"p_i=1/{n}", "Every key gets equal mass."),
        Step("Entropy", sp.latex(value), "H = log n for the uniform distribution."),
    ]
    return pack_number(
        value,
        prompt=f"Compute the attention entropy of a uniform distribution over {n} keys (natural log).",
        latex=sp.latex(value),
        steps=steps,
    )


def sample_rope(rng, difficulty: int) -> dict:
    x = nz(rng, difficulty, limit=5)
    y = rng.randint(-5, 5)
    position = rng.randint(0, 3 + difficulty)
    return {"x": x, "y": y, "position": position, "base": 10000, "d": 2}


def solve_rope(params: dict):
    result = rope_rotate(params)
    xp = sp.sympify(result["value"][0][0])
    yp = sp.sympify(result["value"][0][1])
    # Ask for squared norm (exact integer when input integer) — rotation preserves it.
    value = sp.Integer(params["x"]) ** 2 + sp.Integer(params["y"]) ** 2
    steps = [
        Step("RoPE rotate", sp.latex(sp.Matrix([xp, yp])), "Apply the 2D rotation at the given position."),
        Step("Preserved norm²", sp.latex(value), "Rotations preserve Euclidean length."),
    ]
    return pack_number(
        value,
        prompt=(
            f"After RoPE-rotating the pair ({params['x']}, {params['y']}) at position {params['position']}, "
            "what is the squared L2 norm of the rotated pair?"
        ),
        latex=sp.latex(value),
        steps=steps,
    )


def sample_mips_argmax(rng, difficulty: int) -> dict:
    d = 2 if difficulty < 4 else 3
    n = 3 if difficulty < 5 else 4
    limit = 1 + difficulty // 2
    q = [nz(rng, difficulty, limit=limit) for _ in range(d)]
    X = [[rng.randint(-limit, limit) for _ in range(d)] for _ in range(n)]
    return {"q": q, "X": X}


def solve_mips_argmax(params: dict):
    result = mips({"q": params["q"], "X": params["X"]})
    best = int(result["best_index"])
    score = sp.sympify(result["best_score"]["sstr"])
    steps = [
        Step("Inner products", sp.latex(sp.Matrix([sp.sympify(s["sstr"]) for s in result["scores"]])), "Score every corpus vector."),
        Step("Argmax", str(best), "Pick the index of the largest inner product."),
    ]
    return pack_number(
        sp.Integer(best),
        prompt=f"Find the MIPS index for query {params['q']} against corpus {params['X']}.",
        latex=str(best),
        steps=steps,
    )


def sample_temp_softmax(rng, difficulty: int) -> dict:
    length = 2 if difficulty < 3 else 3
    z = [rng.randint(-2, 2 + difficulty // 2) for _ in range(length)]
    T = rng.choice([1, 2, 5])
    return {"z": z, "T": T}


def solve_temp_softmax(params: dict):
    result = softmax_temperature({"z": params["z"], "T": str(params["T"])})
    weights = [sp.sympify(w) for w in result["value"]]
    # Return the max weight (exact).
    value = max(weights, key=lambda w: float(w.evalf()))
    steps = [
        Step("Scale", rf"z/{params['T']}", "Divide logits by temperature."),
        Step("Softmax", sp.latex(sp.Matrix(weights)), "Normalize the exponentials."),
        Step("Max mass", sp.latex(value), "Read the largest probability."),
    ]
    return pack_number(
        value,
        prompt=f"For logits {params['z']} with temperature T={params['T']}, what is the largest softmax probability?",
        latex=sp.latex(value),
        steps=steps,
    )


def sample_kl_sota(rng, difficulty: int) -> dict:
    del difficulty
    pd = rng.choice([2, 4, 5, 8])
    pn = rng.randint(1, pd - 1)
    qd = rng.choice([2, 4, 5, 8])
    qn = rng.randint(1, qd - 1)
    return {"p": [pn, pd - pn], "q": [qn, qd - qn]}


def solve_kl_sota(params: dict):
    result = kl_discrete({"p": params["p"], "q": params["q"]})
    value = sp.sympify(result["value"])
    steps = [
        Step("Normalize", "p and q as probabilities", "Divide each vector by its mass."),
        Step("KL", sp.latex(value), "Sum p log(p/q)."),
    ]
    return pack_number(
        value,
        prompt=f"Compute KL(p‖q) for unnormalized p={params['p']} and q={params['q']} (natural log).",
        latex=sp.latex(value),
        steps=steps,
    )


GENERATORS = [
    Generator(
        "sota_math",
        "attention_weights",
        "Softmax attention weights",
        "Exact attention row for a short Q/K toy.",
        sample_attn_weights,
        solve_attn_weights,
    ),
    Generator(
        "sota_math",
        "attention_entropy_uniform",
        "Uniform attention entropy",
        "H = log n for a flat attention row.",
        sample_entropy_uniform,
        solve_entropy_uniform,
    ),
    Generator(
        "sota_math",
        "rope_norm",
        "RoPE preserves norm",
        "Squared length after a RoPE 2D rotation.",
        sample_rope,
        solve_rope,
    ),
    Generator(
        "sota_math",
        "mips_argmax",
        "Exact MIPS index",
        "Argmax inner product over a tiny corpus.",
        sample_mips_argmax,
        solve_mips_argmax,
    ),
    Generator(
        "sota_math",
        "temperature_softmax_max",
        "Temperature softmax max mass",
        "Largest probability under softmax(z/T).",
        sample_temp_softmax,
        solve_temp_softmax,
    ),
    Generator(
        "sota_math",
        "kl_discrete",
        "Discrete KL",
        "Exact KL for a 2-class unnormalized pair.",
        sample_kl_sota,
        solve_kl_sota,
    ),
]
