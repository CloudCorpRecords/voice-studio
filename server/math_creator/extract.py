from __future__ import annotations

from typing import Any

import sympy as sp

from server.math_creator.cas import parse_math


def _counts(expr: sp.Basic | sp.MatrixBase) -> dict[str, int]:
    if isinstance(expr, sp.MatrixBase):
        flat = list(expr)
        return {
            "atoms": len(flat),
            "symbols": len(expr.free_symbols),
            "integers": sum(1 for a in flat if getattr(a, "is_Integer", False)),
            "rationals": sum(1 for a in flat if getattr(a, "is_Rational", False) and not getattr(a, "is_Integer", False)),
            "functions": sum(1 for a in flat if isinstance(a, sp.Function)),
            "add": sum(1 for a in flat if isinstance(a, sp.Add)),
            "mul": sum(1 for a in flat if isinstance(a, sp.Mul)),
            "pow": sum(1 for a in flat if isinstance(a, sp.Pow)),
            "rows": int(expr.rows),
            "cols": int(expr.cols),
        }
    atoms = list(expr.atoms())
    return {
        "atoms": len(atoms),
        "symbols": len(expr.free_symbols),
        "integers": sum(1 for a in atoms if a.is_Integer),
        "rationals": sum(1 for a in atoms if a.is_Rational and not a.is_Integer),
        "functions": sum(1 for a in atoms if isinstance(a, sp.Function)),
        "add": expr.count(sp.Add),
        "mul": expr.count(sp.Mul),
        "pow": expr.count(sp.Pow),
    }


def extract_expression(expr_text: str, *, assumptions: dict[str, Any] | None = None) -> dict[str, Any]:
    expr = parse_math(expr_text)
    if isinstance(expr, tuple):
        return {
            "input": expr_text,
            "forms": {
                "srepr": sp.srepr(expr),
                "sstr": sp.sstr(expr),
                "latex": ", ".join(sp.latex(item) for item in expr),
                "pretty": sp.pretty(expr),
            },
            "symbols": [],
            "counts": {"atoms": len(expr)},
            "structure": {"is_tuple": True, "length": len(expr)},
            "polynomial": None,
            "numeric": None,
            "matrix": None,
            "items": [extract_expression(sp.sstr(item)) for item in expr],
            "assumptions_requested": assumptions or {},
            "provenance": {
                "engine": "sympy",
                "parser": "sympy_parser+implicit_multiplication",
            },
        }
    if not isinstance(expr, (sp.Basic, sp.MatrixBase)):
        expr = sp.sympify(expr)

    # Matrices first — they are not Expr and lack is_number / is_polynomial.
    if isinstance(expr, sp.MatrixBase):
        free = sorted(expr.free_symbols, key=lambda s: s.name)
        return {
            "input": expr_text,
            "forms": {
                "srepr": sp.srepr(expr),
                "sstr": sp.sstr(expr),
                "latex": sp.latex(expr),
                "pretty": sp.pretty(expr),
            },
            "symbols": [{"name": sym.name, "assumptions": {}} for sym in free],
            "counts": _counts(expr),
            "structure": {
                "is_matrix": True,
                "shape": list(expr.shape),
                "is_Add": False,
                "is_Mul": False,
                "is_Pow": False,
                "is_polynomial": None,
                "is_rational_function": None,
                "degree_by_symbol": {},
            },
            "polynomial": None,
            "numeric": None,
            "matrix": {
                "shape": list(expr.shape),
                "rank": int(expr.rank()),
                "det": sp.sstr(expr.det()) if expr.shape[0] == expr.shape[1] else None,
                "entries": [[sp.sstr(cell) for cell in row] for row in expr.tolist()],
            },
            "assumptions_requested": assumptions or {},
            "provenance": {
                "engine": "sympy",
                "parser": "sympy_parser+implicit_multiplication",
            },
        }

    free = sorted(getattr(expr, "free_symbols", set()), key=lambda s: s.name)
    symbols = []
    for sym in free:
        symbols.append(
            {
                "name": sym.name,
                "assumptions": {
                    key: bool(getattr(sym, f"is_{key}"))
                    for key in ("real", "complex", "integer", "positive", "negative", "nonzero")
                    if getattr(sym, f"is_{key}", None) is not None
                },
            }
        )

    derivative_order = {}
    for sym in free:
        try:
            derivative_order[sym.name] = int(sp.degree(expr, gen=sym)) if expr.is_polynomial(sym) else None
        except Exception:  # noqa: BLE001
            derivative_order[sym.name] = None

    polynomial = None
    if len(free) == 1:
        sym = free[0]
        if expr.is_polynomial(sym):
            poly = sp.Poly(expr, sym)
            polynomial = {
                "symbol": sym.name,
                "degree": int(poly.degree()),
                "coeffs": [sp.sstr(c) for c in poly.all_coeffs()],
            }

    numeric = None
    if expr.free_symbols == set() and bool(getattr(expr, "is_number", False)):
        try:
            numeric = {
                "exact": sp.sstr(sp.simplify(expr)),
                "float": float(expr.evalf(40)),
                "complex": str(complex(expr.evalf(40))),
            }
        except Exception:  # noqa: BLE001
            numeric = {"exact": sp.sstr(expr)}

    return {
        "input": expr_text,
        "forms": {
            "srepr": sp.srepr(expr),
            "sstr": sp.sstr(expr),
            "latex": sp.latex(expr),
            "pretty": sp.pretty(expr),
        },
        "symbols": symbols,
        "counts": _counts(expr),
        "structure": {
            "is_Add": isinstance(expr, sp.Add),
            "is_Mul": isinstance(expr, sp.Mul),
            "is_Pow": isinstance(expr, sp.Pow),
            "is_polynomial": bool(expr.is_polynomial(*free)) if free else bool(getattr(expr, "is_number", False)),
            "is_rational_function": bool(expr.is_rational_function(*free)) if free else None,
            "degree_by_symbol": derivative_order,
        },
        "polynomial": polynomial,
        "numeric": numeric,
        "matrix": None,
        "assumptions_requested": assumptions or {},
        "provenance": {
            "engine": "sympy",
            "parser": "sympy_parser+implicit_multiplication",
        },
    }


def extract_problem(problem: dict[str, Any]) -> dict[str, Any]:
    """Pull research-useful fields from a generated problem artifact."""
    latex_blobs = [str(problem.get("latex") or "")]
    for block in problem.get("displays") or []:
        if isinstance(block, dict) and block.get("latex"):
            latex_blobs.append(str(block["latex"]))
    for step in problem.get("steps") or []:
        if isinstance(step, dict) and step.get("latex"):
            latex_blobs.append(str(step["latex"]))

    extracted_exprs = []
    for blob in latex_blobs:
        # Best-effort: many latex forms are not directly parseable; keep raw + answer parse.
        extracted_exprs.append({"source": "latex", "raw": blob})
    answer = problem.get("answer")
    answer_extract = None
    if answer:
        try:
            answer_extract = extract_expression(str(answer))
        except (ValueError, AttributeError, TypeError) as exc:
            answer_extract = {"input": str(answer), "error": f"unparseable: {exc}"}

    return {
        "id": problem.get("id"),
        "domain": problem.get("domain"),
        "kind": problem.get("kind"),
        "difficulty": problem.get("difficulty"),
        "seed": problem.get("seed"),
        "composition": problem.get("composition") or [],
        "params": problem.get("params") or {},
        "answer": answer_extract,
        "steps_count": len(problem.get("steps") or []),
        "has_speakable": bool(problem.get("speakable")),
        "verified": bool(problem.get("verified")),
        "latex_blobs": extracted_exprs,
        "features": {
            "numeric_value": problem.get("value"),
            "title": problem.get("title"),
            "blurb": problem.get("blurb"),
        },
        "provenance": {
            "artifact": "math_problem",
            "engine": "voice-studio.math_creator",
        },
    }
