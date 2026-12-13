from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number, pos
from server.math_creator.types import Generator, Step


def sample_choose(rng, difficulty: int) -> dict:
    n = rng.randint(4, 6 + difficulty)
    k = rng.randint(1, min(4, n))
    return {"n": n, "k": k}


def solve_choose(params: dict):
    n, k = int(params["n"]), int(params["k"])
    value = sp.binomial(n, k)
    steps = [
        Step("Binomial coefficient", sp.latex(value), f"C({n}, {k}) = n! / (k! (n-k)!)."),
    ]
    return pack_number(
        value,
        prompt=f"A club with {n} members chooses a committee of {k}. How many committees are there?",
        latex=rf"\binom{{{n}}}{{{k}}}",
        steps=steps,
    )


def sample_perm(rng, difficulty: int) -> dict:
    n = rng.randint(4, 6 + difficulty)
    k = rng.randint(1, min(3, n))
    return {"n": n, "k": k}


def solve_perm(params: dict):
    n, k = int(params["n"]), int(params["k"])
    value = sp.factorial(n) // sp.factorial(n - k)
    steps = [
        Step("Permutation", sp.latex(value), f"P({n}, {k}) = n! / (n-k)!."),
    ]
    return pack_number(
        value,
        prompt=f"How many ways can {k} distinct prizes be awarded to {n} people, at most one prize each?",
        latex=rf"P({n},{k})",
        steps=steps,
    )


def sample_union(rng, difficulty: int) -> dict:
    both = pos(rng, difficulty, lo=0, hi=4 + difficulty)
    only_a = pos(rng, difficulty, lo=0, hi=8 + difficulty)
    only_b = pos(rng, difficulty, lo=0, hi=8 + difficulty)
    return {"only_a": only_a, "only_b": only_b, "both": both}


def solve_union(params: dict):
    only_a = int(params["only_a"])
    only_b = int(params["only_b"])
    both = int(params["both"])
    a = only_a + both
    b = only_b + both
    union = only_a + only_b + both
    steps = [
        Step("Sizes", rf"|A|={a},\ |B|={b},\ |A\cap B|={both}", "Recover the set sizes from the exclusive counts."),
        Step("Inclusion-exclusion", str(union), "|A ∪ B| = |A| + |B| − |A ∩ B|."),
    ]
    return pack_number(
        sp.Integer(union),
        prompt=(
            f"|A| = {a}, |B| = {b}, and |A ∩ B| = {both}. "
            "How many elements are in A ∪ B?"
        ),
        latex=r"|A\cup B| = |A| + |B| - |A\cap B|",
        steps=steps,
    )


GENERATORS = [
    Generator("combinatorics", "combination", "Committees", "Unordered selections.", sample_choose, solve_choose),
    Generator("combinatorics", "permutation", "Prize orders", "Injections from prizes to people.", sample_perm, solve_perm),
    Generator("combinatorics", "inclusion", "Inclusion-exclusion", "Size of a union of two sets.", sample_union, solve_union),
]
