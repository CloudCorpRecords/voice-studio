from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number, pos
from server.math_creator.types import Generator, Step

_FORMS: list[tuple[str, str]] = [
    ("(p AND q) OR r", "or_and"),
    ("(p OR q) AND NOT r", "or_not"),
    ("p XOR q XOR r", "xor3"),
    ("(p IMPLIES q) AND r", "impl_r"),
    ("NOT p AND (q OR r)", "not_or"),
]


def _holds(key: str, p: bool, q: bool, r: bool) -> bool:
    if key == "or_and":
        return (p and q) or r
    if key == "or_not":
        return (p or q) and (not r)
    if key == "xor3":
        return (p ^ q) ^ r
    if key == "impl_r":
        return ((not p) or q) and r
    if key == "not_or":
        return (not p) and (q or r)
    raise ValueError(key)


def sample_logic(rng, difficulty: int) -> dict:
    del difficulty
    label, key = rng.choice(_FORMS)
    return {"label": label, "key": key}


def solve_logic(params: dict):
    key = str(params["key"])
    count = 0
    for p in (False, True):
        for q in (False, True):
            for r in (False, True):
                if _holds(key, p, q, r):
                    count += 1
    steps = [
        Step("Truth table", "8", "Three Boolean variables give 8 assignments."),
        Step("Satisfying rows", str(count), "Count the assignments that make the formula true."),
    ]
    return pack_number(
        sp.Integer(count),
        prompt=(
            f"How many truth assignments of p, q, and r satisfy {params['label']}? "
            "XOR is exclusive or, and IMPLIES is the material conditional."
        ),
        latex=str(params["label"]).replace(" ", r"\ "),
        steps=steps,
    )


def sample_sequence(rng, difficulty: int) -> dict:
    return {
        "a": rng.randint(-bandish(difficulty), bandish(difficulty)),
        "d": pos(rng, difficulty, lo=1, hi=3 + difficulty),
        "n": rng.randint(4, 6 + difficulty),
    }


def bandish(difficulty: int) -> int:
    return {1: 4, 2: 6, 3: 9, 4: 12, 5: 15}[difficulty]


def solve_sequence(params: dict):
    a = sp.Integer(params["a"])
    d = sp.Integer(params["d"])
    n = sp.Integer(params["n"])
    term = a + (n - 1) * d
    steps = [
        Step("Closed form", sp.latex(a + (n - 1) * d), "The nth term of an arithmetic sequence is a + (n − 1)d."),
    ]
    return pack_number(
        term,
        prompt=f"An arithmetic sequence starts at {a} and has common difference {d}. What is term number {n}?",
        latex=sp.latex(term),
        steps=steps,
    )


def sample_fib(rng, difficulty: int) -> dict:
    return {"n": rng.randint(6, 8 + difficulty)}


def solve_fib(params: dict):
    n = int(params["n"])
    first, second = 1, 1
    for _ in range(2, n):
        first, second = second, first + second
    value = 1 if n == 1 else second
    steps = [
        Step("Recurrence", "F_1=1,\\ F_2=1,\\ F_n=F_{n-1}+F_{n-2}", f"Iterate the recurrence up to n = {n}."),
        Step("Term", str(value), f"F_{n} = {value}."),
    ]
    return pack_number(
        sp.Integer(value),
        prompt=f"The Fibonacci sequence is defined by F_1 = 1, F_2 = 1, and F_n = F_(n-1) + F_(n-2). Compute F_{n}.",
        latex=rf"F_{{{n}}}",
        steps=steps,
    )


def sample_graph(rng, difficulty: int) -> dict:
    n = rng.randint(4, 5 if difficulty < 4 else 6)

    def edge(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    edges: set[tuple[int, int]] = {edge(i, (i + 1) % n) for i in range(n)}
    extras = rng.randint(0, n)
    for _ in range(extras * 2):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a == b:
            continue
        edges.add(edge(a, b))
    degrees = [0] * n
    for a, b in edges:
        degrees[a] += 1
        degrees[b] += 1
    return {"degrees": degrees, "edges": len(edges)}


def solve_graph(params: dict):
    degrees = [int(d) for d in params["degrees"]]
    total = sum(degrees)
    if total % 2 != 0:
        raise ValueError("odd degree sum")
    edges = total // 2
    steps = [
        Step("Degree sum", str(total), "The handshaking lemma says the sum of degrees is twice the number of edges."),
        Step("Edges", str(edges), "Divide the degree sum by 2."),
    ]
    pretty = ", ".join(str(d) for d in degrees)
    return pack_number(
        sp.Integer(edges),
        prompt=f"A graph has degree sequence ({pretty}). How many edges does it have?",
        latex=rf"\frac{{1}}{{2}}({'+'.join(str(d) for d in degrees)})",
        steps=steps,
    )


def sample_modpow(rng, difficulty: int) -> dict:
    return {
        "base": rng.randint(2, 5 + difficulty),
        "exp": rng.randint(3, 6 + difficulty),
        "mod": rng.randint(5, 9 + difficulty * 2),
    }


def solve_modpow(params: dict):
    base = int(params["base"])
    exp = int(params["exp"])
    mod = int(params["mod"])
    value = pow(base, exp, mod)
    steps = [
        Step(
            "Binary exponent",
            rf"{base}^{{{exp}}} \bmod {mod}",
            f"Reduce {base} to the {exp} modulo {mod} by successive squaring.",
        ),
        Step("Residue", str(value), f"The residue in range 0 to {mod - 1} is {value}."),
    ]
    return pack_number(
        sp.Integer(value),
        prompt=f"Compute {base}^{exp} mod {mod}, as a residue from 0 to {mod - 1}.",
        latex=rf"{base}^{{{exp}}} \bmod {mod}",
        steps=steps,
    )


GENERATORS = [
    Generator("discrete", "truth_count", "Truth count", "Number of satisfying assignments of a 3-variable formula.", sample_logic, solve_logic),
    Generator("discrete", "arithmetic_term", "Arithmetic term", "Closed form of an arithmetic sequence.", sample_sequence, solve_sequence),
    Generator("discrete", "fibonacci", "Fibonacci term", "Iterate a linear recurrence.", sample_fib, solve_fib),
    Generator("discrete", "handshaking", "Handshaking lemma", "Edge count from a realized degree sequence.", sample_graph, solve_graph),
    Generator("discrete", "mod_power", "Modular power", "Integer powers reduced modulo n.", sample_modpow, solve_modpow),
]
