from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number, pos
from server.math_creator.types import Generator, Step

_PRIMES = [2, 3, 5, 7, 11, 13]


def sample_gcd(rng, difficulty: int) -> dict:
    g = pos(rng, difficulty, lo=1, hi=4 + difficulty)
    a = g * pos(rng, difficulty, lo=1, hi=6)
    b = g * pos(rng, difficulty, lo=1, hi=6)
    return {"a": a, "b": b}


def solve_gcd(params: dict):
    a = int(params["a"])
    b = int(params["b"])
    s, t, g = sp.gcdex(a, b)
    steps = [
        Step("Euclidean algorithm", sp.latex(g), f"gcd({a}, {b}) divides both integers."),
        Step(
            "Bézout coefficients",
            sp.latex(sp.Eq(s * a + t * b, g)),
            f"One integer solution of {a}s + {b}t = gcd is s = {s}, t = {t}.",
        ),
    ]
    return pack_number(
        g,
        prompt=f"Compute gcd({a}, {b}).",
        latex=rf"\gcd({a},{b})",
        steps=steps,
    )


def sample_inverse(rng, difficulty: int) -> dict:
    mod = rng.randint(5, 8 + difficulty * 2)
    for _ in range(40):
        a = rng.randint(2, mod - 1)
        if sp.gcd(a, mod) == 1:
            return {"a": a, "mod": mod}
    return {"a": 3, "mod": 7}


def solve_inverse(params: dict):
    a = int(params["a"])
    mod = int(params["mod"])
    if sp.gcd(a, mod) != 1:
        raise ValueError("not invertible")
    inv = pow(a, -1, mod)
    steps = [
        Step("Coprime", rf"\gcd({a},{mod})=1", "An inverse exists because a and the modulus are coprime."),
        Step("Inverse", str(inv), f"Find the residue x with {a}x ≡ 1 mod {mod}."),
    ]
    return pack_number(
        sp.Integer(inv),
        prompt=f"Find the modular inverse of {a} modulo {mod}, as a residue from 0 to {mod - 1}.",
        latex=rf"{a}x \equiv 1 \pmod{{{mod}}}",
        steps=steps,
    )


def sample_crt(rng, difficulty: int) -> dict:
    del difficulty
    for _ in range(40):
        m1 = rng.choice(_PRIMES)
        m2 = rng.choice(_PRIMES)
        if m1 == m2:
            continue
        a1 = rng.randint(0, m1 - 1)
        a2 = rng.randint(0, m2 - 1)
        return {"a1": a1, "m1": m1, "a2": a2, "m2": m2}
    return {"a1": 2, "m1": 3, "a2": 3, "m2": 5}


def solve_crt(params: dict):
    a1, m1 = int(params["a1"]), int(params["m1"])
    a2, m2 = int(params["a2"]), int(params["m2"])
    residue, modulus = sp.ntheory.modular.solve_congruence((a1, m1), (a2, m2))
    residue = int(residue) % int(modulus)
    steps = [
        Step("Moduli", rf"{m1}\cdot {m2}={m1 * m2}", "The moduli are distinct primes, so they are coprime."),
        Step(
            "Simultaneous solution",
            str(residue),
            f"The unique solution modulo {modulus} is {residue}.",
        ),
    ]
    return pack_number(
        sp.Integer(residue),
        prompt=f"Solve x ≡ {a1} (mod {m1}) and x ≡ {a2} (mod {m2}). Give the residue modulo {m1 * m2}.",
        latex=rf"x \equiv {residue} \pmod{{{int(modulus)}}}",
        steps=steps,
    )


def sample_divisors(rng, difficulty: int) -> dict:
    factors = rng.sample(_PRIMES, k=2 if difficulty < 4 else 3)
    exponents = [pos(rng, difficulty, lo=1, hi=2 + difficulty // 3) for _ in factors]
    n = 1
    for prime, exp in zip(factors, exponents):
        n *= prime**exp
    return {"n": n}


def solve_divisors(params: dict):
    n = int(params["n"])
    factors = sp.factorint(n)
    count = 1
    for exp in factors.values():
        count *= exp + 1
    pretty = r"\cdot ".join(f"{p}^{{{e}}}" for p, e in sorted(factors.items()))
    steps = [
        Step("Prime factorization", pretty or "1", "Factor n into primes."),
        Step(
            "Divisor function",
            str(count),
            "If n is a product of p_i to the e_i, the divisor count is the product of (e_i + 1).",
        ),
    ]
    return pack_number(
        sp.Integer(count),
        prompt=f"How many positive divisors does {n} have?",
        latex=pretty or "1",
        steps=steps,
    )


GENERATORS = [
    Generator("number_theory", "gcd", "GCD and Bézout", "Greatest common divisor, with Bézout coefficients in the steps.", sample_gcd, solve_gcd),
    Generator("number_theory", "mod_inverse", "Modular inverse", "Residue inverse when gcd(a, n) = 1.", sample_inverse, solve_inverse),
    Generator("number_theory", "crt", "Chinese remainder", "Simultaneous congruences for two prime moduli.", sample_crt, solve_crt),
    Generator("number_theory", "divisor_count", "Divisor count", "Number of positive divisors from the prime factorization.", sample_divisors, solve_divisors),
]
