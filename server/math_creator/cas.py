from __future__ import annotations

import re
import warnings
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
from sympy.utilities.exceptions import SymPyDeprecationWarning

from server.math_creator.expanded import feature_ids as expanded_feature_ids
from server.math_creator.expanded import run_expanded
from server.math_creator.frontier import feature_ids as frontier_feature_ids
from server.math_creator.frontier import frontier_tool_catalog, run_frontier
from server.math_creator.rlhf import feature_ids as rlhf_feature_ids
from server.math_creator.rlhf import rlhf_tool_catalog, run_rlhf
from server.math_creator.sota import feature_ids, run_sota, sota_tool_catalog

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_TRANSFORMS_STRICT = standard_transformations
_TUPLEISH_RE = re.compile(r"\([^)]*,[^)]*\)")


def parse_math(
    expr: str,
    *,
    locals_map: dict[str, Any] | None = None,
    allow_implicit: bool = True,
) -> sp.Expr:
    text = (expr or "").strip()
    if not text:
        raise ValueError("expression is required")
    # Catalog/TeX cleanup often leaves comma-tuples; those become Mul(Tuple(...)) under
    # implicit multiplication and emit SymPy deprecation noise. Refuse early.
    if _TUPLEISH_RE.search(text) and "Matrix" not in text:
        raise ValueError(f"refusing tuple-like expression: {text[:80]}")
    local_dict = dict(locals_map or {})
    # Prefer explicit symbols that researchers commonly use.
    for name in ("x", "y", "z", "t", "n", "k", "a", "b", "c", "i", "j"):
        local_dict.setdefault(name, sp.symbols(name))
    local_dict.setdefault("I", sp.I)
    local_dict.setdefault("E", sp.E)
    local_dict.setdefault("pi", sp.pi)
    local_dict.setdefault("oo", sp.oo)
    transforms = _TRANSFORMS if allow_implicit else _TRANSFORMS_STRICT
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=SymPyDeprecationWarning,
                message=r".*non-Expr arguments.*",
            )
            parsed = parse_expr(
                text,
                local_dict=local_dict,
                transformations=transforms,
                evaluate=False,
            )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"could not parse expression: {exc}") from exc
    if isinstance(parsed, sp.Tuple):
        raise ValueError(f"parsed to Tuple, not an expression: {text[:80]}")
    if isinstance(parsed, sp.Basic):
        try:
            for node in sp.preorder_traversal(parsed):
                if isinstance(node, sp.Tuple):
                    raise ValueError(f"expression contains Tuple nodes: {text[:80]}")
        except ValueError:
            raise
        except Exception:  # noqa: BLE001
            pass
    return parsed


def _matrix(value: Any) -> sp.Matrix:
    if isinstance(value, sp.MatrixBase):
        return sp.Matrix(value)
    if isinstance(value, str):
        parsed = parse_math(value)
        if isinstance(parsed, sp.MatrixBase):
            return sp.Matrix(parsed)
        raise ValueError("expected a matrix expression")
    if isinstance(value, (list, tuple)):
        return sp.Matrix(value)
    raise ValueError("matrix must be a list-of-lists, Matrix, or parseable string")


def _as_forms(expr: sp.Expr | sp.MatrixBase) -> dict[str, Any]:
    return {
        "srepr": sp.srepr(expr),
        "sstr": sp.sstr(expr),
        "latex": sp.latex(expr),
        "pretty": sp.pretty(expr),
        "python": str(expr),
    }


def compute(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    name = (op or "").strip().lower()
    if not name:
        raise ValueError("op is required")

    if name in {"parse", "identity"}:
        expr = parse_math(str(payload.get("expr", "")))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "simplify":
        expr = sp.simplify(parse_math(str(payload["expr"])))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "expand":
        expr = sp.expand(parse_math(str(payload["expr"])))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "factor":
        expr = sp.factor(parse_math(str(payload["expr"])))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "collect":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        out = sp.collect(expr, symbol)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "diff":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        order = int(payload.get("order", 1))
        out = sp.diff(expr, symbol, order)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "integrate":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        limits = payload.get("limits")
        if limits:
            lo = parse_math(str(limits[0]))
            hi = parse_math(str(limits[1]))
            out = sp.integrate(expr, (symbol, lo, hi))
        else:
            out = sp.integrate(expr, symbol)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "limit":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        point = parse_math(str(payload.get("point", "0")))
        direction = str(payload.get("dir", "+-"))
        out = sp.limit(expr, symbol, point, dir=direction)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "series":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        point = parse_math(str(payload.get("point", "0")))
        n = int(payload.get("n", 6))
        out = expr.series(symbol, point, n).removeO()
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "solve":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        sols = sp.solve(expr, symbol)
        rendered = [_as_forms(sol if isinstance(sol, sp.Basic) else sp.sympify(sol)) for sol in sols]
        return {
            "op": name,
            "count": len(sols),
            "solutions": rendered,
            "value": [item["sstr"] for item in rendered],
        }

    if name == "nsolve":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        guess = float(payload.get("guess", 0.0))
        sol = sp.nsolve(expr, symbol, guess)
        return {"op": name, "value": str(sol), "result": _as_forms(sp.sympify(sol))}

    if name == "subs":
        expr = parse_math(str(payload["expr"]))
        mapping = payload.get("mapping") or {}
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("mapping object is required")
        pairs = {parse_math(str(k)): parse_math(str(v)) for k, v in mapping.items()}
        out = expr.subs(pairs)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "evalf":
        expr = parse_math(str(payload["expr"]))
        precision = int(payload.get("precision", 25))
        out = expr.evalf(precision)
        return {"op": name, "value": str(out), "result": _as_forms(out), "precision": precision}

    if name == "matrix":
        action = str(payload.get("action", "det")).lower()
        matrix = _matrix(payload.get("matrix"))
        if action == "det":
            out: Any = matrix.det()
        elif action == "inv":
            out = matrix.inv()
        elif action == "rref":
            out, pivots = matrix.rref()
            return {
                "op": name,
                "action": action,
                "result": _as_forms(out),
                "pivots": list(pivots),
                "value": sp.sstr(out),
            }
        elif action == "eigenvals":
            vals = matrix.eigenvals()
            return {
                "op": name,
                "action": action,
                "value": {sp.sstr(k): int(v) for k, v in vals.items()},
                "result": {sp.latex(k): int(v) for k, v in vals.items()},
            }
        elif action == "eigenvects":
            vects = matrix.eigenvects()
            payload_out = []
            for val, mult, basis in vects:
                payload_out.append(
                    {
                        "eigenvalue": _as_forms(val),
                        "multiplicity": int(mult),
                        "basis": [_as_forms(vec) for vec in basis],
                    }
                )
            return {"op": name, "action": action, "eigenvects": payload_out}
        elif action == "rank":
            out = sp.Integer(matrix.rank())
        elif action == "nullspace":
            basis = matrix.nullspace()
            return {
                "op": name,
                "action": action,
                "basis": [_as_forms(vec) for vec in basis],
                "value": [sp.sstr(vec) for vec in basis],
            }
        elif action == "charpoly":
            symbol = parse_math(str(payload.get("symbol", "lambda")))
            out = matrix.charpoly(symbol).as_expr()
        elif action == "transpose":
            out = matrix.T
        elif action == "trace":
            out = matrix.trace()
        elif action == "solve":
            rhs = payload.get("rhs")
            if rhs is None:
                b = sp.zeros(matrix.rows, 1)
            else:
                b = _matrix(rhs)
                if b.shape == (1, matrix.rows):
                    b = b.T
            sol, params = matrix.gauss_jordan_solve(b)
            return {
                "op": name,
                "action": action,
                "result": _as_forms(sol),
                "params": [_as_forms(p) for p in params],
                "value": sp.sstr(sol),
            }
        else:
            raise ValueError(f"unknown matrix action {action}")
        return {"op": name, "action": action, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "apart":
        expr = parse_math(str(payload["expr"]))
        symbol = parse_math(str(payload.get("symbol", "x")))
        out = sp.apart(expr, symbol)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "together":
        expr = sp.together(parse_math(str(payload["expr"])))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "trigsimp":
        expr = sp.trigsimp(parse_math(str(payload["expr"])))
        return {"op": name, "result": _as_forms(expr), "value": sp.sstr(expr)}

    if name == "rewrite":
        expr = parse_math(str(payload["expr"]))
        hint = str(payload.get("hint", "exp"))
        hint_map = {
            "exp": sp.exp,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "Pow": sp.Pow,
            "tractable": sp.exp,
        }
        target = hint_map.get(hint)
        if target is None:
            raise ValueError("hint must be exp|sin|cos|tan|Pow")
        out = expr.rewrite(target)
        return {"op": name, "hint": hint, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "gcd":
        a = parse_math(str(payload["a"]))
        b = parse_math(str(payload["b"]))
        out = sp.gcd(a, b)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "lcm":
        a = parse_math(str(payload["a"]))
        b = parse_math(str(payload["b"]))
        out = sp.lcm(a, b)
        return {"op": name, "result": _as_forms(out), "value": sp.sstr(out)}

    if name == "latex":
        expr = parse_math(str(payload["expr"]))
        return {"op": name, "value": sp.latex(expr), "result": _as_forms(expr)}

    # SOTA algorithmic math (attention, NIAH, MIPS, sketching, info theory).
    if name in feature_ids() or name.startswith("sota_"):
        return run_sota(name, payload)

    # RLHF / preference optimization math (PPO, DPO, GAE, Bradley–Terry, …).
    if name in rlhf_feature_ids() or name.startswith("rlhf_"):
        return run_rlhf(name, payload)

    # Frontier research math (Langlands, derived AG, HoTT, AKSZ, modular, …).
    if name in frontier_feature_ids() or name.startswith("frontier_"):
        return run_frontier(name, payload)

    # Expanded 500-feature classical/ML catalog.
    if name in expanded_feature_ids():
        return run_expanded(name, payload)

    known = [
        "parse",
        "simplify",
        "expand",
        "factor",
        "collect",
        "diff",
        "integrate",
        "limit",
        "series",
        "solve",
        "nsolve",
        "subs",
        "evalf",
        "matrix",
        "apart",
        "together",
        "trigsimp",
        "rewrite",
        "gcd",
        "lcm",
        "latex",
        *[item["id"] for item in sota_tool_catalog()],
        *[item["id"] for item in rlhf_tool_catalog()],
        *[item["id"] for item in frontier_tool_catalog()],
    ]
    raise ValueError(f"unknown op; use {'|'.join(known)}")


def tool_catalog() -> list[dict[str, Any]]:
    return [
        {"id": "parse", "group": "cas", "summary": "Parse an expression into SymPy forms."},
        {"id": "simplify", "group": "cas", "summary": "Simplify an expression."},
        {"id": "expand", "group": "cas", "summary": "Expand products and powers."},
        {"id": "factor", "group": "cas", "summary": "Factor an expression over the rationals."},
        {"id": "collect", "group": "cas", "summary": "Collect powers of a symbol."},
        {"id": "diff", "group": "cas", "summary": "Differentiate with respect to a symbol."},
        {"id": "integrate", "group": "cas", "summary": "Indefinite or definite integration."},
        {"id": "limit", "group": "cas", "summary": "Compute a limit."},
        {"id": "series", "group": "cas", "summary": "Taylor / Laurent series truncation."},
        {"id": "solve", "group": "cas", "summary": "Solve an equation symbolically."},
        {"id": "nsolve", "group": "cas", "summary": "Numerically solve from a guess."},
        {"id": "subs", "group": "cas", "summary": "Substitute symbols with expressions."},
        {"id": "evalf", "group": "cas", "summary": "High-precision numerical evaluation."},
        {"id": "apart", "group": "cas", "summary": "Partial fraction decomposition."},
        {"id": "together", "group": "cas", "summary": "Combine rational terms over a common denominator."},
        {"id": "trigsimp", "group": "cas", "summary": "Trigonometric simplification."},
        {"id": "rewrite", "group": "cas", "summary": "Rewrite in exp|sin|cos|tan|Pow form."},
        {"id": "gcd", "group": "cas", "summary": "Greatest common divisor of two expressions."},
        {"id": "lcm", "group": "cas", "summary": "Least common multiple of two expressions."},
        {
            "id": "matrix",
            "group": "linalg",
            "summary": "det|inv|rref|rank|trace|eigenvals|eigenvects|nullspace|charpoly|transpose|solve.",
        },
        {"id": "latex", "group": "render", "summary": "Render LaTeX for an expression."},
        *sota_tool_catalog(),
        *rlhf_tool_catalog(),
        *frontier_tool_catalog(),
    ]
