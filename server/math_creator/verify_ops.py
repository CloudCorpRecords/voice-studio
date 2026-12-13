from __future__ import annotations

from typing import Any

import sympy as sp

from server.math_creator.cas import parse_math


def verify_equivalence(left: str, right: str, *, symbolics: list[str] | None = None) -> dict[str, Any]:
    a = parse_math(left)
    b = parse_math(right)
    diff = sp.simplify(a - b)
    exact = diff == 0
    numeric_ok = None
    probes = []
    free = list((a.free_symbols | b.free_symbols))
    if free and not exact:
        rng_vals = [-2, -1, 1, 2, sp.Rational(1, 2), sp.Rational(3, 2)]
        hits = 0
        checks = 0
        for idx, val in enumerate(rng_vals):
            mapping = {sym: val + (idx % 3) for sym in free}
            try:
                gap = complex((a.subs(mapping) - b.subs(mapping)).evalf(30))
            except Exception as exc:  # noqa: BLE001
                probes.append({"mapping": {s.name: str(mapping[s]) for s in free}, "error": str(exc)})
                continue
            checks += 1
            ok = abs(gap) < 1e-8
            hits += int(ok)
            probes.append(
                {
                    "mapping": {s.name: str(mapping[s]) for s in free},
                    "gap": str(gap),
                    "ok": ok,
                }
            )
        numeric_ok = checks > 0 and hits == checks
    elif exact:
        numeric_ok = True

    return {
        "left": left,
        "right": right,
        "exact": bool(exact),
        "difference": sp.sstr(diff),
        "difference_latex": sp.latex(diff),
        "numeric_ok": numeric_ok,
        "probes": probes,
        "equivalent": bool(exact or numeric_ok),
        "method": "simplify(left-right)==0 with numeric probes",
    }


def verify_identity(expr: str) -> dict[str, Any]:
    parsed = parse_math(expr)
    simplified = sp.simplify(parsed)
    return {
        "expr": expr,
        "simplified": sp.sstr(simplified),
        "holds": bool(simplified == 0 or simplified is sp.true),
        "latex": sp.latex(simplified),
    }


def verify_solution(equation: str, symbol: str, candidate: str) -> dict[str, Any]:
    eq = parse_math(equation)
    sym = parse_math(symbol)
    value = parse_math(candidate)
    residual = sp.simplify(eq.subs({sym: value}))
    return {
        "equation": equation,
        "symbol": symbol,
        "candidate": candidate,
        "residual": sp.sstr(residual),
        "satisfies": residual == 0,
    }
