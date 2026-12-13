from __future__ import annotations

import random
from typing import Any

import sympy as sp

from server.math_creator.compose import (
    apply_op,
    op_sentence,
    sample_ops,
    solve_bridge,
    solve_composition,
    solve_multipart,
)
from server.math_creator.domains import GENERATORS
from server.math_creator.types import Generator, Solved

DOMAIN_META: dict[str, dict[str, str]] = {
    "algebra": {"title": "Algebra", "blurb": "Equations, systems, and exact evaluation."},
    "calculus": {"title": "Calculus", "blurb": "Derivatives, integrals, and critical points."},
    "linear_algebra": {"title": "Linear algebra", "blurb": "Determinants, rank, products, inverses, and quadratic forms."},
    "probability": {"title": "Probability", "blurb": "Coins, dice, Bayes, conditionals, and expectation."},
    "number_theory": {"title": "Number theory", "blurb": "GCD, inverses, congruences, and divisors."},
    "combinatorics": {"title": "Combinatorics", "blurb": "Choices, orders, and inclusion-exclusion."},
    "discrete": {"title": "Discrete math", "blurb": "Logic, recurrences, graphs, and modular powers."},
    "geometry": {"title": "Geometry", "blurb": "Distances, areas, circles, and midpoints."},
    "optimization": {"title": "Optimization", "blurb": "Quadratic minima and directional derivatives."},
    "ml_math": {"title": "ML math", "blurb": "Norms, softmax, sigmoid, cross-entropy, and KL."},
    "series": {"title": "Series", "blurb": "Arithmetic, geometric, and telescoping sums."},
    "complex": {"title": "Complex", "blurb": "Modulus, products, and conjugates."},
    "sota_math": {
        "title": "SOTA algorithmic math",
        "blurb": "Attention, RoPE/NIAH, MIPS, temperature softmax, and discrete info theory.",
    },
    "rlhf_math": {
        "title": "RLHF / preference math",
        "blurb": "Bradley–Terry, DPO, PPO clip, policy ratios, and KL-shaped rewards.",
    },
}

_BY_KIND: dict[str, Generator] = {gen.kind: gen for gen in GENERATORS}


def list_domains() -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for gen in GENERATORS:
        bucket = grouped.setdefault(
            gen.domain,
            {
                "id": gen.domain,
                "title": DOMAIN_META[gen.domain]["title"],
                "blurb": DOMAIN_META[gen.domain]["blurb"],
                "kinds": [],
            },
        )
        bucket["kinds"].append({"id": gen.kind, "title": gen.title, "blurb": gen.blurb})
    return [grouped[key] for key in DOMAIN_META if key in grouped]


def resolve(kind: str, params: dict[str, Any]) -> Solved:
    if kind == "composition":
        base = resolve(str(params["base_kind"]), dict(params["base_params"]))
        return solve_composition(base, list(params["ops"]))
    if kind == "multipart":
        parts = []
        for index, part in enumerate(params["parts"]):
            label = "AB"[index]
            parts.append((label, resolve(str(part["kind"]), dict(part["params"]))))
        return solve_multipart(parts)
    if kind == "bridge":
        first = resolve(str(params["first_kind"]), dict(params["first_params"]))
        second = resolve(str(params["second_kind"]), dict(params["second_params"]))
        return solve_bridge(first, second, dict(params["bridge"]))
    gen = _BY_KIND.get(kind)
    if gen is None:
        raise KeyError(f"unknown problem kind {kind}")
    return gen.solve(params)


def _same(expr: sp.Expr, answer: str) -> bool:
    other = sp.sympify(answer)
    diff = sp.simplify(expr - other)
    if diff == 0:
        return True
    if getattr(diff, "is_number", False):
        try:
            gap = complex(diff.evalf(40))
        except (TypeError, ValueError):
            return False
        return abs(gap) < 1e-8
    return False


def _verified(kind: str, params: dict[str, Any], solved: Solved) -> bool:
    again = resolve(kind, params)
    if again.answer != solved.answer or again.answer_latex != solved.answer_latex:
        return False
    if kind == "composition":
        base = resolve(str(params["base_kind"]), dict(params["base_params"]))
        if base.value is None:
            return False
        expr = sp.sympify(base.value)
        for op in params["ops"]:
            expr = sp.simplify(apply_op(expr, op))
        return _same(expr, solved.answer)
    if kind == "multipart":
        return all(
            _verified(str(part["kind"]), dict(part["params"]), resolve(str(part["kind"]), dict(part["params"])))
            for part in params["parts"]
        )
    if kind == "bridge":
        first = resolve(str(params["first_kind"]), dict(params["first_params"]))
        second = resolve(str(params["second_kind"]), dict(params["second_params"]))
        if first.value is None or second.value is None:
            return False
        recomputed = solve_bridge(first, second, dict(params["bridge"]))
        return recomputed.answer == solved.answer
    if solved.value is None:
        return bool(solved.answer)
    return _same(sp.sympify(solved.value), solved.answer)


def _artifact(
    *,
    kind: str,
    params: dict[str, Any],
    domain: str,
    title: str,
    blurb: str,
    difficulty: int,
    seed: int,
    index: int,
    composition: list[dict[str, str]],
) -> dict[str, Any]:
    solved = resolve(kind, params)
    return {
        "id": f"math-{seed}-{index:02d}",
        "domain": domain,
        "kind": kind,
        "title": title,
        "blurb": blurb,
        "difficulty": difficulty,
        "seed": seed,
        "index": index,
        "prompt": solved.prompt,
        "latex": solved.latex,
        "answer": solved.answer,
        "answer_latex": solved.answer_latex,
        "steps": [step.to_dict() for step in solved.steps],
        "speakable": solved.speakable,
        "composition": composition,
        "params": params,
        "value": solved.value,
        "verified": _verified(kind, params, solved),
        "displays": solved.displays,
    }


def _pool(domains: list[str] | None) -> list[Generator]:
    if not domains:
        return list(GENERATORS)
    wanted = set(domains)
    unknown = wanted - set(DOMAIN_META)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown domains: {names}")
    pool = [gen for gen in GENERATORS if gen.domain in wanted]
    if not pool:
        raise ValueError("no generators for the requested domains")
    return pool


def _one(
    rng: random.Random,
    pool: list[Generator],
    difficulty: int,
    depth: int,
    seed: int,
    index: int,
) -> dict[str, Any]:
    gen = pool[rng.randrange(len(pool))]
    sub = random.Random(rng.randrange(1, 2_147_483_646))
    params = gen.sample(sub, difficulty)
    base = gen.solve(params)

    if depth >= 3 and base.value is not None and len(pool) >= 2:
        other = pool[sub.randrange(len(pool))]
        other_params = other.sample(sub, difficulty)
        other_solved = other.solve(other_params)
        if other_solved.value is not None:
            mode = sub.choice(["sum", "product", "difference", "ratio"])
            return _artifact(
                kind="bridge",
                params={
                    "first_kind": gen.kind,
                    "first_params": params,
                    "second_kind": other.kind,
                    "second_params": other_params,
                    "bridge": {"mode": mode},
                },
                domain="mixed",
                title=f"{gen.title} ⟷ {other.title}",
                blurb="Two numeric problems bridged by a final exact combination.",
                difficulty=difficulty,
                seed=seed,
                index=index,
                composition=[
                    {"role": "part", "detail": f"A {gen.domain}/{gen.kind}"},
                    {"role": "part", "detail": f"B {other.domain}/{other.kind}"},
                    {"role": "bridge", "detail": mode},
                ],
            )

    if depth > 1 and base.value is not None:
        ops = sample_ops(sub, base.value, depth)
        composition = [{"role": "base", "detail": f"{gen.domain}/{gen.kind}"}]
        for op in ops:
            composition.append({"role": "transform", "detail": op_sentence(op)})
        return _artifact(
            kind="composition",
            params={"base_kind": gen.kind, "base_params": params, "ops": ops},
            domain=gen.domain,
            title=f"{gen.title} chain",
            blurb=gen.blurb,
            difficulty=difficulty,
            seed=seed,
            index=index,
            composition=composition,
        )
    if depth > 1:
        other = pool[sub.randrange(len(pool))]
        other_params = other.sample(sub, difficulty)
        return _artifact(
            kind="multipart",
            params={
                "parts": [
                    {"kind": gen.kind, "params": params},
                    {"kind": other.kind, "params": other_params},
                ]
            },
            domain="mixed",
            title=f"{gen.title} + {other.title}",
            blurb="Two independently solved parts from the selected domains.",
            difficulty=difficulty,
            seed=seed,
            index=index,
            composition=[
                {"role": "part", "detail": f"A {gen.domain}/{gen.kind}"},
                {"role": "part", "detail": f"B {other.domain}/{other.kind}"},
            ],
        )
    return _artifact(
        kind=gen.kind,
        params=params,
        domain=gen.domain,
        title=gen.title,
        blurb=gen.blurb,
        difficulty=difficulty,
        seed=seed,
        index=index,
        composition=[{"role": "base", "detail": f"{gen.domain}/{gen.kind}"}],
    )


def generate_batch(
    *,
    domains: list[str] | None,
    difficulty: int,
    seed: int,
    count: int,
    composition_depth: int,
) -> dict[str, Any]:
    if difficulty not in {1, 2, 3, 4, 5}:
        raise ValueError("difficulty must be 1..5")
    if count < 1 or count > 64:
        raise ValueError("count must be 1..64")
    if composition_depth < 1 or composition_depth > 3:
        raise ValueError("composition_depth must be 1..3")
    pool = _pool(domains)
    rng = random.Random(seed)
    problems: list[dict[str, Any]] = []
    last_error = "none"
    attempts = 0
    limit = count * 12
    while len(problems) < count and attempts < limit:
        attempts += 1
        try:
            problem = _one(rng, pool, difficulty, composition_depth, seed, len(problems))
        except (ValueError, TypeError, KeyError, ZeroDivisionError, sp.SympifyError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if not problem["verified"]:
            last_error = f"unverified {problem['kind']}"
            continue
        problems.append(problem)
    if len(problems) < count:
        raise RuntimeError(f"generated {len(problems)} of {count} problems ({last_error})")
    return {
        "seed": seed,
        "difficulty": difficulty,
        "composition_depth": composition_depth,
        "domains": domains or [item["id"] for item in list_domains()],
        "problems": problems,
    }
