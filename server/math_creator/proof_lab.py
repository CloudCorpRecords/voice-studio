"""Proof certificates, strong counterexample search, theorem-graph helpers."""
from __future__ import annotations

import random
from typing import Any

import sympy as sp

from server.math_creator.cas import parse_math
from server.math_creator.lab_store import (
    certificate_save,
    graph_add_edge,
    graph_add_node,
    graph_get,
    graph_update_node_status,
)
from server.math_creator.verify_ops import verify_equivalence


def _probe_values(seed: int | None = None) -> list[Any]:
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    base: list[Any] = [
        -5,
        -3,
        -2,
        -1,
        1,
        2,
        3,
        5,
        sp.Rational(1, 2),
        sp.Rational(3, 2),
        sp.Rational(-2, 3),
        sp.Integer(0),
        sp.pi,
        sp.E,
        sp.I,
        sp.sqrt(2),
        sp.Rational(7, 5),
    ]
    # seeded extras
    for _ in range(8):
        base.append(sp.Rational(rng.randint(-7, 7), rng.choice([1, 2, 3, 4, 5])))
    return base


def strong_counterexample_search(
    left: str,
    right: str,
    *,
    samples: int = 24,
    seed: int | None = None,
    symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Stress-test left-right with rationals/algebraics/complex + polynomial methods."""
    a = parse_math(left)
    b = parse_math(right)
    diff = sp.simplify(a - b)
    methods: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []

    # 1) Symbolic simplify
    symbolic_zero = diff == 0
    methods.append({"method": "simplify", "ok": bool(symbolic_zero), "difference": sp.sstr(diff)})

    # 2) expand + cancel
    expanded = sp.simplify(sp.expand(diff))
    methods.append({"method": "expand_simplify", "ok": expanded == 0, "difference": sp.sstr(expanded)})
    if expanded == 0:
        symbolic_zero = True

    # 3) trigsimp / powsimp attempts
    for name, fn in (("trigsimp", sp.trigsimp), ("powsimp", sp.powsimp)):
        try:
            out = sp.simplify(fn(diff))
            hit = out == 0
            methods.append({"method": name, "ok": hit, "difference": sp.sstr(out)})
            if hit:
                symbolic_zero = True
        except Exception as exc:  # noqa: BLE001
            methods.append({"method": name, "ok": False, "error": str(exc)})

    if symbols:
        free = [sp.symbols(str(name)) for name in symbols]
    else:
        free = sorted(diff.free_symbols, key=lambda s: s.name)
    if not free:
        free = [sp.symbols("x")]

    # 4) Polynomial / Groebner style: treat as poly in free symbols when possible
    poly_ok = None
    try:
        if all(diff.is_polynomial(s) for s in free):
            poly = sp.Poly(sp.expand(diff), *free)
            poly_ok = poly.is_zero
            methods.append(
                {
                    "method": "polynomial_is_zero",
                    "ok": bool(poly_ok),
                    "total_degree": int(poly.total_degree()) if poly_ok is not None else None,
                }
            )
            if poly_ok:
                symbolic_zero = True
            else:
                # sample a root-ish witness via random evaluation already below
                pass
        else:
            methods.append({"method": "polynomial_is_zero", "ok": None, "note": "not polynomial in free symbols"})
    except Exception as exc:  # noqa: BLE001
        methods.append({"method": "polynomial_is_zero", "ok": False, "error": str(exc)})

    # 5) Multi-domain numeric/symbolic probes
    probes = _probe_values(seed)
    agreements = 0
    checked = 0
    for i, val in enumerate(probes[: max(4, min(samples, len(probes)))]):
        mapping = {}
        for j, sym in enumerate(free):
            # stagger values across symbols
            mapping[sym] = probes[(i + j * 3) % len(probes)]
        # skip likely poles for division/log
        try:
            lv = sp.simplify(a.subs(mapping))
            rv = sp.simplify(b.subs(mapping))
            gap = sp.simplify(lv - rv)
            checked += 1
            if gap == 0:
                agreements += 1
            else:
                # numeric fallback
                try:
                    gnum = complex(gap.evalf(20))
                    if abs(gnum) < 1e-10:
                        agreements += 1
                    else:
                        counterexamples.append(
                            {
                                "mapping": {s.name: sp.sstr(mapping[s]) for s in free},
                                "left": sp.sstr(lv),
                                "right": sp.sstr(rv),
                                "gap": sp.sstr(gap),
                            }
                        )
                except Exception:
                    counterexamples.append(
                        {
                            "mapping": {s.name: sp.sstr(mapping[s]) for s in free},
                            "left": sp.sstr(lv),
                            "right": sp.sstr(rv),
                            "gap": sp.sstr(gap),
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            counterexamples.append(
                {
                    "mapping": {s.name: sp.sstr(mapping[s]) for s in free},
                    "error": str(exc),
                }
            )

    methods.append(
        {
            "method": "multi_domain_probes",
            "ok": checked > 0 and not counterexamples,
            "checked": checked,
            "agreements": agreements,
            "counterexamples": len(counterexamples),
        }
    )

    if symbolic_zero:
        status = "proven"
    elif counterexamples:
        status = "refuted"
    elif checked > 0 and agreements == checked:
        status = "likely"
    else:
        status = "unknown"

    return {
        "op": "strong_counterexample_search",
        "left": left,
        "right": right,
        "status": status,
        "symbolic_zero": bool(symbolic_zero),
        "methods": methods,
        "counterexamples": counterexamples[:8],
        "value": status,
        "seed": seed,
    }


def lean_stub(left: str, right: str, status: str) -> str:
    """Export a Lean 4 + Mathlib sketch (external check via lean_check / lake)."""
    safe_left = left.replace("**", "^")
    safe_right = right.replace("**", "^")
    if status == "proven":
        header = "-- Status: proven (SymPy). External Lean check optional via lake.\n"
        tactic = "  ring"
    elif status == "refuted":
        header = "-- Status: refuted\n"
        tactic = "  -- refuted by counterexample; intentionally unproved\n  sorry"
    else:
        header = f"-- Status: {status}\n"
        tactic = "  sorry"
    return (
        header
        + "import Mathlib.Tactic\n\n"
        + "theorem voice_studio_claim (x : ℤ) :\n"
        + f"    ({safe_left}) = ({safe_right}) := by\n"
        + f"{tactic}\n"
    )


def issue_certificate(
    left: str,
    right: str,
    *,
    session_id: str | None = None,
    seed: int | None = None,
    samples: int = 24,
    persist: bool = True,
) -> dict[str, Any]:
    """Build a machine-readable proof/refutation certificate with Lean stub."""
    strong = strong_counterexample_search(left, right, samples=samples, seed=seed)
    classic = verify_equivalence(left, right)
    status = strong["status"]
    if classic.get("exact") and status != "refuted":
        status = "proven"
        strong["symbolic_zero"] = True

    lean = lean_stub(left, right, status)
    artifact = {
        "claim": {"left": left, "right": right, "form": "equality"},
        "status": status,
        "engine": "voice-studio.math_creator.proof_lab",
        "checks": {
            "strong_search": strong,
            "verify_equivalence": classic,
        },
        "assumptions": [
            "Expressions parsed in SymPy with standard transformations.",
            "proven means symbolic identity after simplify/expand/poly checks.",
            "likely means no counterexample in multi-domain probes.",
            "refuted means an explicit probe disagreed.",
            "Lean stub is export-only unless checked externally.",
        ],
        "lean_stub": lean,
    }
    cert = {
        "claim_left": left,
        "claim_right": right,
        "left": left,
        "right": right,
        "status": status,
        "methods": [m.get("method") for m in strong.get("methods") or []],
        "artifact": artifact,
        "lean_stub": lean,
        "session_id": session_id,
        "value": status,
        "op": "issue_certificate",
    }
    if persist:
        cert = certificate_save(cert)
    # theorem graph linkage
    if session_id:
        node = graph_add_node(
            kind="certificate" if status == "proven" else "conjecture",
            label=f"{left} = {right}",
            status=status,
            session_id=session_id,
            payload={"certificate_id": cert.get("id"), "status": status},
        )
        cert["graph_node_id"] = node["id"]
    return cert


def theorem_graph_assert(
    *,
    session_id: str,
    kind: str,
    label: str,
    status: str = "open",
    payload: dict[str, Any] | None = None,
    depends_on: list[str] | None = None,
) -> dict[str, Any]:
    node = graph_add_node(
        kind=kind,
        label=label,
        status=status,
        session_id=session_id,
        payload=payload,
    )
    edges = []
    for src in depends_on or []:
        edges.append(
            graph_add_edge(
                src=src,
                dst=node["id"],
                relation="supports",
                session_id=session_id,
            )
        )
    return {"op": "theorem_graph_assert", "node": node, "edges": edges, "value": node["id"]}


def theorem_graph_view(session_id: str | None = None, limit: int = 200) -> dict[str, Any]:
    data = graph_get(session_id=session_id, limit=limit)
    data["op"] = "theorem_graph_view"
    return data


def theorem_graph_close(node_id: str, status: str) -> dict[str, Any]:
    if status not in {"proven", "refuted", "open", "likely", "identity", "lemma"}:
        raise ValueError("invalid graph status")
    node = graph_update_node_status(node_id, status)
    return {"op": "theorem_graph_close", "node": node, "value": status}
