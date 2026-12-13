from __future__ import annotations

import random
from typing import Any

import sympy as sp

from server.math_creator.cas import _as_forms
from server.math_creator.common import band, nz
from server.math_creator.rlhf import (
    best_of_n,
    bradley_terry,
    bt_loss,
    dpo_loss,
    gae,
    ppo_clip,
    preference_accuracy,
    rloo_baseline,
)
from server.math_creator.sota import (
    attention_scores,
    flash_blocksize,
    leverage_scores,
    niah_fixture,
    nystrom_approx,
    rope_rotate,
    tensor_sketch,
)


def create_object(kind: str, *, seed: int, difficulty: int = 3, params: dict[str, Any] | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    params = params or {}
    name = (kind or "").strip().lower()

    if name in {"polynomial", "poly"}:
        degree = int(params.get("degree", 2 + difficulty // 2))
        coeffs = [rng.randint(-band(difficulty), band(difficulty)) for _ in range(degree)]
        coeffs.append(nz(rng, difficulty, limit=4))
        x = sp.symbols("x")
        expr = sum(sp.Integer(c) * x**i for i, c in enumerate(coeffs))
        return {
            "kind": "polynomial",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"coeffs": coeffs, "degree": degree},
            "object": _as_forms(sp.expand(expr)),
            "value": sp.sstr(sp.expand(expr)),
        }

    if name in {"matrix", "integer_matrix"}:
        rows = int(params.get("rows", 2 if difficulty < 4 else 3))
        cols = int(params.get("cols", rows))
        limit = int(params.get("limit", 2 + difficulty // 2))
        data = [[rng.randint(-limit, limit) for _ in range(cols)] for _ in range(rows)]
        matrix = sp.Matrix(data)
        return {
            "kind": "matrix",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"rows": rows, "cols": cols, "entries": data},
            "object": _as_forms(matrix),
            "value": sp.sstr(matrix),
            "features": {"rank": int(matrix.rank()), "shape": [rows, cols]},
        }

    if name in {"rational", "rational_function"}:
        x = sp.symbols("x")
        num = nz(rng, difficulty) * x + rng.randint(-band(difficulty), band(difficulty))
        den = nz(rng, difficulty) * x + nz(rng, difficulty, limit=5)
        expr = sp.simplify(num / den)
        return {
            "kind": "rational_function",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"numerator": sp.sstr(num), "denominator": sp.sstr(den)},
            "object": _as_forms(expr),
            "value": sp.sstr(expr),
        }

    if name in {"complex", "gaussian"}:
        a = nz(rng, difficulty)
        b = rng.randint(-band(difficulty), band(difficulty))
        expr = a + b * sp.I
        return {
            "kind": "complex",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"real": a, "imag": b},
            "object": _as_forms(expr),
            "value": sp.sstr(expr),
            "features": {"modulus": sp.sstr(sp.Abs(expr)), "conjugate": sp.sstr(sp.conjugate(expr))},
        }

    if name in {"relation", "identity_candidate"}:
        x = sp.symbols("x")
        a = nz(rng, difficulty, limit=4)
        b = rng.randint(-band(difficulty), band(difficulty))
        left = sp.expand((a * x + b) ** 2)
        right = a**2 * x**2 + 2 * a * b * x + b**2
        return {
            "kind": "identity_candidate",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"a": a, "b": b},
            "left": _as_forms(left),
            "right": _as_forms(right),
            "difference": _as_forms(sp.simplify(left - right)),
            "value": f"{sp.sstr(left)} = {sp.sstr(right)}",
        }

    if name in {"niah", "niah_fixture"}:
        n = int(params.get("n", 8 + difficulty))
        d = int(params.get("d", 4 + difficulty // 2))
        fixture = niah_fixture({"seed": seed, "n": n, "d": d, **{k: v for k, v in params.items() if k not in {"n", "d"}}})
        return {
            "kind": "niah_fixture",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"n": n, "d": d},
            "object": fixture,
            "value": fixture["value"],
        }

    if name in {"attention", "attention_toy"}:
        d = int(params.get("d", 2 if difficulty < 4 else 3))
        n = int(params.get("n", 2 + difficulty // 2))
        limit = 1 + difficulty // 2
        q = [rng.randint(-limit, limit) for _ in range(d)]
        if all(v == 0 for v in q):
            q[0] = 1
        keys = [[rng.randint(-limit, limit) for _ in range(d)] for _ in range(n)]
        values = [[rng.randint(-limit, limit) for _ in range(d)] for _ in range(n)]
        result = attention_scores({"q": q, "K": keys, "V": values, "d": d})
        return {
            "kind": "attention_toy",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"q": q, "K": keys, "V": values, "d": d},
            "object": result,
            "value": result.get("value"),
        }

    if name in {"rope", "rope_pair"}:
        x = nz(rng, difficulty, limit=5)
        y = rng.randint(-band(difficulty), band(difficulty))
        position = int(params.get("position", rng.randint(0, 8)))
        result = rope_rotate({"pairs": [[x, y]], "position": position, "base": params.get("base", 10000), "d": 2})
        return {
            "kind": "rope_pair",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"x": x, "y": y, "position": position},
            "object": result,
            "value": result["value"],
        }

    if name in {"leverage", "leverage_matrix"}:
        rows = int(params.get("rows", 3 if difficulty >= 3 else 2))
        cols = int(params.get("cols", 2))
        limit = int(params.get("limit", 1 + difficulty // 2))
        data = [[rng.randint(-limit, limit) for _ in range(cols)] for _ in range(rows)]
        # Avoid the zero matrix.
        if all(v == 0 for row in data for v in row):
            data[0][0] = 1
        result = leverage_scores({"A": data})
        return {
            "kind": "leverage_matrix",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"matrix": data},
            "object": result,
            "value": result["value"],
        }

    if name in {"sketch", "tensor_sketch"}:
        d = int(params.get("d", 2 + difficulty // 2))
        x = [rng.randint(-2, 2) for _ in range(d)]
        y = [rng.randint(-2, 2) for _ in range(d)]
        result = tensor_sketch({"x": x, "y": y, "D": int(params.get("D", 8)), "degree": int(params.get("degree", 2)), "seed": seed})
        return {
            "kind": "tensor_sketch",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"x": x, "y": y},
            "object": result,
            "value": result.get("value"),
        }

    if name in {"nystrom", "nystrom_kernel"}:
        n = int(params.get("n", 3))
        # Build a simple SPD Gram: A Aᵀ + I
        A = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(n)]
        mat = sp.Matrix(A)
        K = mat * mat.T + sp.eye(n)
        data = [[int(K[i, j]) for j in range(n)] for i in range(n)]
        m = int(params.get("m", max(1, n - 1)))
        result = nystrom_approx({"K": data, "m": m})
        return {
            "kind": "nystrom_kernel",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"K": data, "m": m},
            "object": result,
            "value": result["value"],
        }

    if name in {"flash_blocks", "flash_blocksize"}:
        M = int(params.get("M", 32_768 if difficulty < 4 else 65_536))
        d = int(params.get("d", 32 * difficulty))
        N = int(params.get("N", 512 * difficulty))
        result = flash_blocksize({"M": M, "d": d, "N": N})
        return {
            "kind": "flash_blocksize",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"M": M, "d": d, "N": N},
            "object": result,
            "value": result["value"],
        }

    if name in {"preference_pair", "bt_pair"}:
        rw = rng.randint(0, 2 + difficulty)
        rl = rng.randint(0, 2 + difficulty)
        bt = bradley_terry({"r_w": rw, "r_l": rl})
        loss = bt_loss({"r_w": rw, "r_l": rl})
        return {
            "kind": "preference_pair",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"r_w": rw, "r_l": rl},
            "object": {"bradley_terry": bt, "bt_loss": loss},
            "value": {"prob": bt["value"], "loss": loss["value"]},
        }

    if name in {"dpo_pair", "dpo_example"}:
        log_pw = rng.randint(-1, 2)
        log_pl = rng.randint(-1, 2)
        log_rw = rng.randint(-1, 1)
        log_rl = rng.randint(-1, 1)
        beta = params.get("beta", 1)
        result = dpo_loss(
            {
                "log_pi_w": log_pw,
                "log_pi_l": log_pl,
                "log_ref_w": log_rw,
                "log_ref_l": log_rl,
                "beta": beta,
            }
        )
        return {
            "kind": "dpo_pair",
            "seed": seed,
            "difficulty": difficulty,
            "params": {
                "log_pi_w": log_pw,
                "log_pi_l": log_pl,
                "log_ref_w": log_rw,
                "log_ref_l": log_rl,
                "beta": beta,
            },
            "object": result,
            "value": result["value"],
        }

    if name in {"ppo_step", "ppo_example"}:
        ratio = sp.Rational(rng.randint(5, 15), 10)
        adv = rng.choice([-2, -1, 1, 2, 3])
        eps = params.get("epsilon", "0.2")
        result = ppo_clip({"ratio": sp.sstr(ratio), "advantage": adv, "epsilon": eps})
        return {
            "kind": "ppo_step",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"ratio": sp.sstr(ratio), "advantage": adv, "epsilon": eps},
            "object": result,
            "value": result["value"],
        }

    if name in {"gae_traj", "gae_trajectory"}:
        t = int(params.get("T", 2 + difficulty // 2))
        rewards = [rng.randint(0, 3) for _ in range(t)]
        values = [rng.randint(0, 3) for _ in range(t + 1)]
        result = gae(
            {
                "rewards": rewards,
                "values": values,
                "gamma": params.get("gamma", "0.99"),
                "lam": params.get("lam", "0.95"),
            }
        )
        return {
            "kind": "gae_trajectory",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"rewards": rewards, "values": values},
            "object": result,
            "value": result["value"],
        }

    if name in {"bon", "best_of_n"}:
        n = int(params.get("n", 3 + difficulty))
        rewards = [rng.randint(0, 5 + difficulty) for _ in range(n)]
        result = best_of_n({"rewards": rewards})
        return {
            "kind": "best_of_n",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"rewards": rewards},
            "object": result,
            "value": result["value"],
        }

    if name in {"rloo", "rloo_batch"}:
        n = int(params.get("n", max(2, 2 + difficulty // 2)))
        rewards = [rng.randint(0, 5) for _ in range(n)]
        result = rloo_baseline({"rewards": rewards})
        return {
            "kind": "rloo_batch",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"rewards": rewards},
            "object": result,
            "value": result["value"],
        }

    if name in {"pref_eval", "preference_eval"}:
        n = int(params.get("n", 4))
        rw = [rng.randint(0, 5) for _ in range(n)]
        rl = [rng.randint(0, 5) for _ in range(n)]
        result = preference_accuracy({"r_w": rw, "r_l": rl})
        return {
            "kind": "preference_eval",
            "seed": seed,
            "difficulty": difficulty,
            "params": {"r_w": rw, "r_l": rl},
            "object": result,
            "value": result["value"],
        }

    raise ValueError(
        "unknown create kind; use polynomial|matrix|rational|complex|identity_candidate|"
        "niah_fixture|attention_toy|rope_pair|leverage_matrix|tensor_sketch|nystrom_kernel|flash_blocksize|"
        "preference_pair|dpo_pair|ppo_step|gae_trajectory|best_of_n|rloo_batch|preference_eval"
    )
