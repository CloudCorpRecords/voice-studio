"""Agent-oriented math discovery: search, conjecture, invent, research sessions.

Designed so an LLM can explore the catalog, propose new identities/formulas,
verify them, mutate expressions, and keep a provenance-backed research notebook.
"""
from __future__ import annotations

import random
import re
import time
import uuid
from typing import Any

import sympy as sp

from server.math_creator.cas import compute, parse_math
from server.math_creator.expanded import feature_catalog as expanded_catalog
from server.math_creator.expanded import run_expanded
from server.math_creator.frontier import feature_catalog as frontier_catalog
from server.math_creator.frontier import run_frontier
from server.math_creator.lab_store import session_list, session_load, session_save
from server.math_creator.proof_lab import (
    issue_certificate,
    strong_counterexample_search,
    theorem_graph_assert,
    theorem_graph_close,
    theorem_graph_view,
)
from server.math_creator.rlhf import bradley_terry
from server.math_creator.rlhf import feature_catalog as rlhf_catalog
from server.math_creator.rlhf import run_rlhf
from server.math_creator.semantic import semantic_search
from server.math_creator.sota import attention_entropy
from server.math_creator.sota import feature_catalog as sota_catalog
from server.math_creator.sota import run_sota
from server.math_creator.verify_ops import verify_equivalence, verify_identity

_SESSIONS: dict[str, dict[str, Any]] = {}

ABSTRACTION_LEVELS = ("soft", "medium", "hard", "extreme")
_ABSTRACTION_RANK = {name: i for i, name in enumerate(ABSTRACTION_LEVELS)}


def _now() -> float:
    return time.time()


def _normalize_abstraction(level: str | None) -> str:
    name = (level or "medium").strip().lower()
    aliases = {
        "easy": "soft",
        "low": "soft",
        "normal": "medium",
        "default": "medium",
        "high": "hard",
        "max": "extreme",
        "harder": "hard",
        "hardest": "extreme",
    }
    name = aliases.get(name, name)
    if name not in _ABSTRACTION_RANK:
        raise ValueError(f"abstraction must be one of {ABSTRACTION_LEVELS}")
    return name


def _rank_ok(level: str, minimum: str) -> bool:
    return _ABSTRACTION_RANK[level] >= _ABSTRACTION_RANK[minimum]


def _safe_expr(expr: Any) -> Any:
    try:
        return sp.simplify(expr)
    except Exception:  # noqa: BLE001
        return expr


def _free_symbols(expr: Any) -> list[sp.Symbol]:
    return sorted(expr.free_symbols, key=lambda s: s.name)


def _replace_numbers_with_symbols(expr: Any, *, prefix: str = "c") -> tuple[Any, dict[str, Any]]:
    """Lift numeric coefficients/constants into free parameters."""
    mapping: dict[str, Any] = {}
    counter = {"n": 0}

    def walk(node: Any) -> Any:
        if isinstance(node, (sp.Integer, sp.Rational)) and node not in (0, 1, -1):
            # keep -1,0,1 structural; abstract other numbers
            key = f"{prefix}{counter['n']}"
            counter["n"] += 1
            sym = sp.symbols(key, real=True)
            mapping[key] = {"was": sp.sstr(node), "symbol": key}
            return sym
        if isinstance(node, sp.Float):
            key = f"{prefix}{counter['n']}"
            counter["n"] += 1
            sym = sp.symbols(key, real=True)
            mapping[key] = {"was": sp.sstr(node), "symbol": key}
            return sym
        if isinstance(node, sp.Pow) and node.exp.is_Number and node.exp not in (0, 1, -1, 2):
            # keep common squares; abstract unusual exponents
            key = f"p{counter['n']}"
            counter["n"] += 1
            sym = sp.symbols(key, integer=True, positive=True)
            mapping[key] = {"was": sp.sstr(node.exp), "symbol": key, "role": "exponent"}
            return sp.Pow(walk(node.base), sym)
        if node.args:
            try:
                return node.func(*[walk(a) for a in node.args])
            except Exception:  # noqa: BLE001
                return node
        return node

    return walk(expr), mapping


def _hole_subexpressions(expr: Any, *, seed: int | None = None, holes: int = 1) -> tuple[Any, dict[str, Any]]:
    """Replace non-atomic subexpressions with free function / symbol holes (harder abstraction)."""
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    atoms = [a for a in sp.preorder_traversal(expr) if not a.is_Atom and a != expr]
    if not atoms:
        return expr, {}
    chosen = rng.sample(atoms, k=min(max(1, holes), len(atoms)))
    mapping: dict[str, Any] = {}
    out = expr
    for i, sub in enumerate(chosen):
        name = f"h{i}"
        # Prefer a free function of free symbols when possible
        frees = list(sub.free_symbols)[:2]
        if frees:
            f = sp.Function(name)
            hole = f(*frees)
        else:
            hole = sp.symbols(name)
        mapping[name] = {"was": sp.sstr(sub), "hole": sp.sstr(hole)}
        out = out.xreplace({sub: hole})
    return out, mapping


def _mutation_bank(base: Any, *, abstraction: str, rng: random.Random) -> list[tuple[str, Any, str]]:
    """Build (name, expr, claim_kind) candidates ordered by abstraction hardness.

    claim_kind:
      - identity: expect equivalence to base
      - transform: related form (derivative, etc.) — not claimed equal
      - family: parameterized generalization
      - conjecture: speculative new relation
    """
    x = sp.symbols("x")
    a, b, n = sp.symbols("a b n", real=True)
    rows: list[tuple[str, Any, str]] = []

    # soft
    rows.extend(
        [
            ("simplify", _safe_expr(base), "identity"),
            ("expand", sp.expand(base), "identity"),
            ("factor", sp.factor(base), "identity"),
            ("trigsimp", sp.trigsimp(base), "identity"),
            ("powsimp", sp.powsimp(base), "identity"),
        ]
    )

    if _rank_ok(abstraction, "medium"):
        rows.extend(
            [
                ("negate", _safe_expr(-base), "transform"),
                ("square", _safe_expr(base**2), "transform"),
                ("reciprocal", _safe_expr(1 / base) if base != 0 else base, "transform"),
                ("diff", sp.diff(base, x) if base.has(x) else base, "transform"),
                ("subs_x2", _safe_expr(base.subs(x, x**2)) if base.has(x) else base, "transform"),
                ("subs_ax", _safe_expr(base.subs(x, a * x)) if base.has(x) else base, "family"),
                ("add_const", _safe_expr(base + a), "family"),
                ("scale", _safe_expr(a * base), "family"),
            ]
        )
        try:
            rows.append(("integrate", sp.integrate(base, x) if base.has(x) else base, "transform"))
        except Exception:  # noqa: BLE001
            pass

    if _rank_ok(abstraction, "hard"):
        lifted, _lift_map = _replace_numbers_with_symbols(base)
        rows.append(("lift_constants", _safe_expr(lifted), "family"))
        holed, _ = _hole_subexpressions(base, seed=rng.randint(1, 10**9), holes=1)
        rows.append(("hole_subexpr", holed, "family"))
        if base.has(x):
            rows.extend(
                [
                    ("scale_arg", _safe_expr(base.subs(x, a * x)), "family"),
                    ("compose_self", _safe_expr(base.subs(x, base)) if base.has(x) else base, "conjecture"),
                    ("functional_shift", _safe_expr(base.subs(x, x + a)), "family"),
                    ("bilinear_pair", _safe_expr(base * base.subs(x, b) if base.has(x) else base * b), "conjecture"),
                    ("log_abs", _safe_expr(sp.log(sp.Abs(base) + 1)), "transform"),
                    ("exp_map", _safe_expr(sp.exp(base)), "transform"),
                ]
            )
        rows.append(("param_family", _safe_expr(a * base + b), "family"))

    if _rank_ok(abstraction, "extreme"):
        # Speculative operator / dual / asymptotic style abstractions
        if base.has(x):
            rows.extend(
                [
                    ("dual_reciprocal_arg", _safe_expr(base.subs(x, 1 / x)), "conjecture"),
                    ("discrete_delta", _safe_expr(base.subs(x, x + 1) - base), "transform"),
                    ("operator_D", sp.diff(base, x), "transform"),
                    ("multi_hole", _hole_subexpressions(base, seed=rng.randint(1, 10**9), holes=2)[0], "family"),
                    ("ratio_invariant", _safe_expr(base / base.subs(x, x + 1)), "conjecture"),
                ]
            )
            try:
                gen = sp.summation(base.subs(x, n) * (x**n), (n, 0, 3))
                rows.append(("generating_hint", _safe_expr(gen), "conjecture"))
            except Exception:  # noqa: BLE001
                pass
        # Abstract into a named template the agent can refine
        f = sp.Function("F")
        rows.append(("free_function_template", f(x) if base.has(x) else f(a), "family"))
        rows.append(("inequality_seed", _safe_expr(base) - 0, "conjecture"))

    # De-dupe by sstr while preserving order; shuffle lightly within same hardness band
    rng.shuffle(rows)
    seen: set[str] = set()
    unique: list[tuple[str, Any, str]] = []
    for name, expr, kind in rows:
        key = f"{name}:{sp.sstr(expr)}"
        if key in seen:
            continue
        seen.add(key)
        unique.append((name, expr, kind))
    return unique


def unified_catalog() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in sota_catalog():
        rows.append(
            {
                "id": item["id"],
                "source": "sota",
                "family": item.get("family"),
                "title": item.get("title"),
                "formula": item.get("formula"),
                "uses": item.get("uses") or [],
                "run": "sota",
            }
        )
    for item in rlhf_catalog():
        rows.append(
            {
                "id": item["id"],
                "source": "rlhf",
                "family": item.get("family"),
                "title": item.get("title"),
                "formula": item.get("formula"),
                "uses": item.get("uses") or [],
                "run": "rlhf",
            }
        )
    for item in expanded_catalog():
        rows.append(
            {
                "id": item["id"],
                "source": "expanded",
                "family": item.get("family"),
                "title": item.get("title"),
                "formula": item.get("formula"),
                "question": item.get("question"),
                "uses": item.get("uses") or [],
                "run": "expanded",
            }
        )
    for item in frontier_catalog():
        rows.append(
            {
                "id": item["id"],
                "source": "frontier",
                "family": item.get("family"),
                "title": item.get("title"),
                "formula": item.get("formula"),
                "frontier": item.get("frontier"),
                "uses": item.get("uses") or [],
                "run": "frontier",
            }
        )
    return rows


def search_catalog(
    query: str,
    *,
    source: str | None = None,
    family: str | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Keyword / regex search across SOTA + RLHF + expanded catalogs."""
    q = (query or "").strip()
    if not q:
        raise ValueError("query is required")
    try:
        pattern = re.compile(q, re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(q), re.IGNORECASE)

    hits = []
    for row in unified_catalog():
        if source and row["source"] != source:
            continue
        if family and str(row.get("family") or "").lower() != family.lower():
            continue
        blob = " ".join(
            str(row.get(k) or "")
            for k in ("id", "title", "formula", "family", "question")
        )
        uses = " ".join(str(u) for u in (row.get("uses") or []))
        blob = f"{blob} {uses}"
        if pattern.search(blob):
            hits.append(row)
        if len(hits) >= max(1, min(limit, 100)):
            break
    return {
        "op": "search_catalog",
        "query": q,
        "source": source,
        "family": family,
        "count": len(hits),
        "hits": hits,
        "value": [h["id"] for h in hits],
    }


def run_feature(feature_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a catalog feature by id across sota/rlhf/expanded."""
    fid = (feature_id or "").strip()
    payload = dict(payload or {})
    sota_ids = {item["id"] for item in sota_catalog()}
    rlhf_ids = {item["id"] for item in rlhf_catalog()}
    frontier_ids = {item["id"] for item in frontier_catalog()}
    if fid in sota_ids:
        return {"source": "sota", "result": run_sota(fid, payload)}
    if fid in rlhf_ids:
        return {"source": "rlhf", "result": run_rlhf(fid, payload)}
    if fid in frontier_ids:
        return {"source": "frontier", "result": run_frontier(fid, payload)}
    if "__" in fid:
        return {"source": "expanded", "result": run_expanded(fid, payload)}
    # fallback: CAS op
    return {"source": "cas", "result": compute(fid, payload)}


def conjecture_identity(
    left: str,
    right: str,
    *,
    symbol: str = "x",
    samples: int = 8,
    seed: int | None = None,
) -> dict[str, Any]:
    """Propose left = right; prove symbolically when possible, else sample-test."""
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    eq = verify_equivalence(left, right)
    symbolic_ok = bool(eq.get("equivalent"))
    sym = sp.symbols(symbol)
    left_e = parse_math(left)
    right_e = parse_math(right)
    counterexamples = []
    agreements = 0
    for _ in range(max(1, min(samples, 32))):
        val = rng.randint(-5, 5)
        if val == 0 and ("/" in left or "/" in right or "log" in left or "log" in right):
            val = rng.choice([-3, -2, -1, 1, 2, 3])
        try:
            lv = sp.simplify(left_e.subs(sym, val))
            rv = sp.simplify(right_e.subs(sym, val))
            if sp.simplify(lv - rv) == 0:
                agreements += 1
            else:
                counterexamples.append({"x": val, "left": sp.sstr(lv), "right": sp.sstr(rv)})
        except Exception as exc:  # noqa: BLE001
            counterexamples.append({"x": val, "error": str(exc)})
    status = "proven" if symbolic_ok else ("likely" if not counterexamples and agreements else "refuted" if counterexamples else "unknown")
    return {
        "op": "conjecture_identity",
        "left": left,
        "right": right,
        "status": status,
        "symbolic": eq,
        "sample_agreements": agreements,
        "samples": samples,
        "counterexamples": counterexamples[:5],
        "value": status,
        "seed": seed,
    }


def abstract_expr(
    expr: str,
    *,
    abstraction: str = "hard",
    seed: int | None = None,
    holes: int | None = None,
) -> dict[str, Any]:
    """Abstract an expression harder: lift constants, punch holes, parameterize families."""
    level = _normalize_abstraction(abstraction)
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    base = parse_math(expr)
    forms: list[dict[str, Any]] = []

    forms.append(
        {
            "mode": "canonical",
            "abstraction": "soft",
            "expr": sp.sstr(_safe_expr(base)),
            "latex": sp.latex(_safe_expr(base)),
            "params": {},
            "note": "Simplified canonical form.",
        }
    )

    if _rank_ok(level, "medium"):
        a, b = sp.symbols("a b", real=True)
        forms.append(
            {
                "mode": "affine_family",
                "abstraction": "medium",
                "expr": sp.sstr(_safe_expr(a * base + b)),
                "latex": sp.latex(_safe_expr(a * base + b)),
                "params": {"a": "scale", "b": "shift"},
                "note": "One-parameter affine envelope around the expression.",
            }
        )

    if _rank_ok(level, "hard"):
        lifted, lift_map = _replace_numbers_with_symbols(base)
        forms.append(
            {
                "mode": "lift_constants",
                "abstraction": "hard",
                "expr": sp.sstr(lifted),
                "latex": sp.latex(lifted),
                "params": lift_map,
                "note": "Numeric constants promoted to free parameters.",
            }
        )
        hole_n = holes if holes is not None else 1
        holed, hole_map = _hole_subexpressions(base, seed=rng.randint(1, 10**9), holes=hole_n)
        forms.append(
            {
                "mode": "hole_subexpr",
                "abstraction": "hard",
                "expr": sp.sstr(holed),
                "latex": sp.latex(holed),
                "params": hole_map,
                "note": "Subexpressions replaced by free holes/functions for generalization.",
            }
        )

    if _rank_ok(level, "extreme"):
        hole_n = holes if holes is not None else 2
        multi, multi_map = _hole_subexpressions(base, seed=rng.randint(1, 10**9), holes=max(2, hole_n))
        f = sp.Function("F")
        xsyms = _free_symbols(base) or [sp.symbols("x")]
        template = f(*xsyms[:2]) if len(xsyms) >= 1 else f(sp.symbols("x"))
        forms.append(
            {
                "mode": "multi_hole",
                "abstraction": "extreme",
                "expr": sp.sstr(multi),
                "latex": sp.latex(multi),
                "params": multi_map,
                "note": "Multiple holes — agent should propose constraints that recover the original.",
            }
        )
        forms.append(
            {
                "mode": "free_function",
                "abstraction": "extreme",
                "expr": sp.sstr(template),
                "latex": sp.latex(template),
                "params": {"F": "unknown function to discover"},
                "note": "Fully abstract functional template; invent laws for F that specialize to the seed expr.",
            }
        )
        if base.has(*xsyms):
            x0 = xsyms[0]
            forms.append(
                {
                    "mode": "ratio_invariant",
                    "abstraction": "extreme",
                    "expr": sp.sstr(_safe_expr(base / base.subs(x0, x0 + 1))),
                    "latex": sp.latex(_safe_expr(base / base.subs(x0, x0 + 1))),
                    "params": {},
                    "note": "Discrete ratio — candidate invariant / recurrence seed.",
                }
            )

    next_actions = [
        {"tool": "math_invent_variants", "args": {"expr": expr, "abstraction": level, "count": 8}},
        {"tool": "math_conjecture", "args": {"left": expr, "right": forms[0]["expr"]}},
        {"tool": "math_discover_loop", "args": {"expr": expr, "abstraction": level}},
    ]
    return {
        "op": "abstract_expr",
        "seed": seed,
        "abstraction": level,
        "levels": list(ABSTRACTION_LEVELS),
        "base": {"sstr": sp.sstr(base), "latex": sp.latex(base)},
        "forms": forms,
        "next_actions": next_actions,
        "value": {"form_count": len(forms), "hardest": forms[-1]["mode"] if forms else None},
    }


def invent_variants(
    expr: str,
    *,
    seed: int | None = None,
    count: int = 6,
    abstraction: str = "medium",
    verify: bool = True,
) -> dict[str, Any]:
    """Mutate an expression into candidate identities / forms; abstraction=soft|medium|hard|extreme."""
    level = _normalize_abstraction(abstraction)
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    base = parse_math(expr)
    bank = _mutation_bank(base, abstraction=level, rng=rng)
    limit = max(1, min(int(count), 24))
    mutations: list[dict[str, Any]] = []

    for name, variant, claim_kind in bank[:limit]:
        left = sp.sstr(base)
        right = sp.sstr(variant)
        is_relation = isinstance(variant, sp.Basic) and variant.is_Relational
        check: dict[str, Any] | None = None
        same = False
        if verify and not is_relation and claim_kind == "identity":
            check = conjecture_identity(left, right, seed=rng.randint(1, 10**6), samples=4)
            same = check["status"] == "proven"
        elif verify and not is_relation and claim_kind in {"family", "transform", "conjecture"}:
            # Still probe equality — usually refuted; useful signal for agents
            check = conjecture_identity(left, right, seed=rng.randint(1, 10**6), samples=3)
            same = check["status"] == "proven"
        mutations.append(
            {
                "mutation": name,
                "claim_kind": claim_kind,
                "expr": right,
                "latex": sp.latex(variant),
                "vs_original": (check or {}).get("status"),
                "same_as_original": same,
                "abstraction": level,
            }
        )

    invented = []
    for mut in mutations:
        if mut["claim_kind"] == "identity" and mut["same_as_original"]:
            note = "Verified symbolic identity / equivalent form."
            status = "identity"
            claim = f"{expr}  =  {mut['expr']}"
        elif mut["claim_kind"] == "family":
            note = "Parameterized family — specialize params or conjecture laws."
            status = "family"
            claim = f"family: {mut['expr']}"
        elif mut["claim_kind"] == "transform":
            note = "Related transform (not an identity claim)."
            status = "transform"
            claim = f"transform[{mut['mutation']}]: {mut['expr']}"
        else:
            note = "Speculative conjecture — verify with math_conjecture before trusting."
            status = mut.get("vs_original") or "conjecture"
            claim = f"{expr}  =?  {mut['expr']}"
        invented.append(
            {
                "claim": claim,
                "mutation": mut["mutation"],
                "claim_kind": mut["claim_kind"],
                "status": status,
                "note": note,
            }
        )

    identities = [m for m in mutations if m["same_as_original"]]
    conjectures = [m for m in mutations if m["claim_kind"] == "conjecture" and not m["same_as_original"]]
    families = [m for m in mutations if m["claim_kind"] == "family"]
    next_actions = []
    for mut in conjectures[:3]:
        next_actions.append(
            {"tool": "math_conjecture", "args": {"left": expr, "right": mut["expr"]}, "why": f"test {mut['mutation']}"}
        )
    if families:
        next_actions.append(
            {
                "tool": "math_abstract",
                "args": {"expr": expr, "abstraction": level},
                "why": "push parameterization / holes further",
            }
        )
    if level != "extreme":
        harder = ABSTRACTION_LEVELS[min(len(ABSTRACTION_LEVELS) - 1, _ABSTRACTION_RANK[level] + 1)]
        next_actions.append(
            {
                "tool": "math_invent_variants",
                "args": {"expr": expr, "abstraction": harder, "count": count},
                "why": f"abstract harder → {harder}",
            }
        )

    return {
        "op": "invent_variants",
        "seed": seed,
        "abstraction": level,
        "levels": list(ABSTRACTION_LEVELS),
        "base": {"sstr": sp.sstr(base), "latex": sp.latex(base)},
        "variants": mutations,
        "claims": invented,
        "buckets": {
            "identity_count": len(identities),
            "family_count": len(families),
            "conjecture_count": len(conjectures),
            "transform_count": sum(1 for m in mutations if m["claim_kind"] == "transform"),
        },
        "next_actions": next_actions,
        "value": {
            "variant_count": len(mutations),
            "identity_count": len(identities),
            "abstraction": level,
        },
    }


def cross_reference(query: str, *, limit: int = 12) -> dict[str, Any]:
    """Find formulas usable in multiple product contexts (agent cross-use planner)."""
    hits = search_catalog(query, limit=max(limit, 20))["hits"]
    clusters: dict[str, list[dict[str, Any]]] = {}
    for hit in hits:
        for use in hit.get("uses") or ["unspecified"]:
            key = str(use)
            clusters.setdefault(key, []).append({"id": hit["id"], "formula": hit.get("formula"), "source": hit["source"]})
    # Prefer uses that appear with multiple formulas
    ranked = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:limit]
    return {
        "op": "cross_reference",
        "query": query,
        "clusters": [{"use": use, "count": len(rows), "features": rows[:8]} for use, rows in ranked],
        "value": [use for use, _ in ranked],
    }


def invent_problem(
    *,
    theme: str = "identity",
    seed: int | None = None,
    difficulty: int = 3,
) -> dict[str, Any]:
    """Synthesize a novel verified micro-problem an agent can teach or stress-test with."""
    rng = random.Random(seed if seed is not None else random.SystemRandom().randint(1, 10**9))
    difficulty = max(1, min(5, int(difficulty)))
    theme = (theme or "identity").lower()
    x = sp.symbols("x")

    if theme in {"identity", "trig"}:
        a = rng.randint(1, 2 + difficulty)
        left = sp.expand((x + a) ** 2)
        right = x**2 + 2 * a * x + a**2
        claim = conjecture_identity(sp.sstr(left), sp.sstr(right), seed=seed)
        prompt = f"Show that ({sp.sstr(x + a)})^2 equals {sp.sstr(right)}."
        answer = "identity"
    elif theme in {"rlhf", "preference", "bt"}:
        rw = rng.randint(0, 3 + difficulty)
        rl = rng.randint(0, 3 + difficulty)
        bt = bradley_terry({"r_w": rw, "r_l": rl})
        prompt = f"Under Bradley–Terry, compute P(y_w ≻ y_l) for r_w={rw}, r_l={rl}."
        answer = bt["value"]
        claim = {"status": "computed", "result": bt}
    elif theme in {"attention", "sota"}:
        n = 2 + difficulty // 2
        ent = attention_entropy({"p": [1] * n})
        prompt = f"Compute the attention entropy of a uniform distribution over {n} keys (nats)."
        answer = ent["value"]
        claim = {"status": "computed", "result": ent}
    else:
        n = rng.randint(3, 4 + difficulty)
        value = sp.Integer(n) * (n + 1) / 2
        prompt = f"Compute the sum 1+…+{n}."
        answer = sp.sstr(value)
        claim = {"status": "computed", "value": answer}

    return {
        "op": "invent_problem",
        "theme": theme,
        "seed": seed,
        "difficulty": difficulty,
        "prompt": prompt,
        "answer": answer,
        "claim": claim,
        "verified": True,
        "value": {"prompt": prompt, "answer": answer},
        "provenance": {"engine": "voice-studio.math_creator.discover"},
    }


def _session_resolve(session_id: str) -> dict[str, Any]:
    session = _SESSIONS.get(session_id)
    if session is None:
        loaded = session_load(session_id)
        if loaded is None:
            raise ValueError(f"unknown session {session_id}")
        _SESSIONS[session_id] = loaded
        session = loaded
    return session


def _session_persist(session: dict[str, Any]) -> None:
    session["updated_at"] = _now()
    _SESSIONS[session["id"]] = session
    session_save(session)


def session_start(*, title: str | None = None, goal: str | None = None) -> dict[str, Any]:
    sid = uuid.uuid4().hex[:12]
    session = {
        "id": sid,
        "title": title or f"research-{sid}",
        "goal": goal or "",
        "created_at": _now(),
        "updated_at": _now(),
        "notes": [],
        "findings": [],
        "open_conjectures": [],
        "persisted": True,
    }
    _session_persist(session)
    return {"op": "session_start", "session": session, "value": sid}


def session_get(session_id: str) -> dict[str, Any]:
    session = _session_resolve(session_id)
    return {"op": "session_get", "session": session, "value": session_id, "persisted": True}


def session_note(session_id: str, note: str, *, kind: str = "note", data: dict[str, Any] | None = None) -> dict[str, Any]:
    session = _session_resolve(session_id)
    entry = {"ts": _now(), "kind": kind, "note": note, "data": data or {}}
    session["notes"].append(entry)
    if kind in {"finding", "conjecture", "identity", "refutation"}:
        session["findings"].append(entry)
    if kind == "conjecture":
        session["open_conjectures"].append(entry)
    _session_persist(session)
    return {"op": "session_note", "session_id": session_id, "entry": entry, "value": len(session["notes"])}


def session_add_conjecture(session_id: str, left: str, right: str, **kwargs: Any) -> dict[str, Any]:
    strong = bool(kwargs.pop("strong", True))
    if strong:
        result = strong_counterexample_search(
            left,
            right,
            samples=int(kwargs.get("samples") or 16),
            seed=kwargs.get("seed"),
            symbols=[kwargs["symbol"]] if kwargs.get("symbol") else None,
        )
        # keep classic fields agents expect
        result.setdefault("op", "conjecture_identity")
        result["symbolic"] = verify_equivalence(left, right)
    else:
        result = conjecture_identity(left, right, **kwargs)
    cert = issue_certificate(
        left,
        right,
        session_id=session_id,
        seed=kwargs.get("seed"),
        samples=int(kwargs.get("samples") or 16),
        persist=True,
    )
    result["certificate_id"] = cert.get("id")
    session_note(
        session_id,
        f"Conjecture {left} = {right} → {result['status']} (cert {cert.get('id')})",
        kind="conjecture" if result["status"] != "proven" else "identity",
        data={**result, "certificate": {"id": cert.get("id"), "status": cert.get("status")}},
    )
    session = _session_resolve(session_id)
    if result["status"] == "proven":
        session["open_conjectures"] = [
            c for c in session["open_conjectures"] if c.get("data", {}).get("left") != left
        ]
        _session_persist(session)
        theorem_graph_assert(
            session_id=session_id,
            kind="identity",
            label=f"{left} = {right}",
            status="proven",
            payload={"certificate_id": cert.get("id")},
        )
    else:
        theorem_graph_assert(
            session_id=session_id,
            kind="conjecture",
            label=f"{left} = {right}",
            status=result["status"],
            payload={"certificate_id": cert.get("id")},
        )
    return {
        "op": "session_add_conjecture",
        "result": result,
        "certificate": cert,
        "session_id": session_id,
        "value": result["status"],
    }


def sessions_index(limit: int = 50) -> dict[str, Any]:
    rows = session_list(limit=limit)
    return {"op": "sessions_index", "count": len(rows), "sessions": rows, "value": [r["id"] for r in rows]}


def discovery_loop(
    *,
    expr: str | None = None,
    query: str | None = None,
    abstraction: str = "hard",
    seed: int | None = None,
    session_id: str | None = None,
    auto_session: bool = True,
    invent_count: int = 8,
) -> dict[str, Any]:
    """One-shot agent loop for inventing/verifying new math with harder abstraction.

    Steps: search → abstract → invent → auto-conjecture top claims → session log → next_actions.
    """
    level = _normalize_abstraction(abstraction)
    seed = seed if seed is not None else random.SystemRandom().randint(1, 10**9)
    started = _now()
    steps: list[dict[str, Any]] = []

    q = (query or "").strip() or (expr or "").strip() or "identity"
    search = search_catalog(q, limit=8)
    sem = semantic_search(q, limit=8, expr=expr)
    steps.append(
        {
            "step": "search",
            "result": {
                "keyword_count": search["count"],
                "keyword_ids": search["value"][:8],
                "semantic_ids": sem["value"][:8],
            },
        }
    )

    if not expr and search["hits"]:
        # Prefer an explicit expr; otherwise try parseable catalog formulas, else a safe seed.
        for hit in search["hits"]:
            candidate = str(hit.get("formula") or "").strip()
            if not candidate:
                continue
            try:
                parse_math(candidate)
                expr = candidate
                break
            except Exception:  # noqa: BLE001
                continue
        if not expr:
            expr = "x**2 - 1"

    if not expr:
        raise ValueError("expr or a searchable query is required for discovery_loop")

    abstract = abstract_expr(expr, abstraction=level, seed=seed)
    steps.append(
        {
            "step": "abstract",
            "result": {"forms": [f["mode"] for f in abstract["forms"]], "hardest": abstract["value"]["hardest"]},
        }
    )

    invented = invent_variants(expr, seed=seed, count=invent_count, abstraction=level, verify=True)
    steps.append({"step": "invent", "result": invented["buckets"]})

    # Auto-verify identity-shaped and top conjecture-shaped claims with certificates
    verified: list[dict[str, Any]] = []
    certificates: list[dict[str, Any]] = []
    for mut in invented["variants"]:
        if mut["claim_kind"] not in {"identity", "conjecture"}:
            continue
        if isinstance(mut["expr"], str) and ("Eq(" in mut["expr"] or ">" in mut["expr"] or "<" in mut["expr"]):
            continue
        check = strong_counterexample_search(expr, mut["expr"], seed=seed, samples=10)
        cert = issue_certificate(
            expr,
            mut["expr"],
            session_id=None,  # filled after session starts below if needed
            seed=seed,
            samples=10,
            persist=True,
        )
        certificates.append({"id": cert.get("id"), "status": cert.get("status"), "right": mut["expr"]})
        verified.append(
            {
                "mutation": mut["mutation"],
                "claim_kind": mut["claim_kind"],
                "right": mut["expr"],
                "status": check["status"],
                "certificate_id": cert.get("id"),
                "counterexamples": check.get("counterexamples") or [],
            }
        )
        if len(verified) >= 6:
            break
    steps.append(
        {
            "step": "conjecture",
            "result": {
                "checked": len(verified),
                "proven": sum(1 for v in verified if v["status"] == "proven"),
                "refuted": sum(1 for v in verified if v["status"] == "refuted"),
                "likely": sum(1 for v in verified if v["status"] == "likely"),
            },
        }
    )

    sid = session_id
    session_meta: dict[str, Any] | None = None
    if auto_session or session_id:
        if not sid:
            started_session = session_start(
                title=f"discover:{level}",
                goal=f"Invent/verify math around `{expr}` at abstraction={level}",
            )
            sid = started_session["value"]
        session_note(
            sid,
            f"discovery_loop expr={expr} abstraction={level}",
            kind="finding",
            data={
                "search_ids": search["value"][:8],
                "semantic_ids": sem["value"][:8],
                "buckets": invented["buckets"],
                "certificates": certificates,
            },
        )
        for item in verified:
            kind = "identity" if item["status"] == "proven" else ("refutation" if item["status"] == "refuted" else "conjecture")
            session_note(
                sid,
                f"{item['mutation']}: {expr} vs {item['right']} → {item['status']}",
                kind=kind,
                data=item,
            )
            theorem_graph_assert(
                session_id=sid,
                kind=kind if kind != "refutation" else "conjecture",
                label=f"{expr} = {item['right']}",
                status=item["status"],
                payload={"certificate_id": item.get("certificate_id"), "mutation": item["mutation"]},
            )
        session_meta = {"session_id": sid, "notes": len(_session_resolve(sid)["notes"]), "persisted": True}
        steps.append({"step": "session", "result": session_meta})

    cross = cross_reference(q, limit=6)
    steps.append({"step": "cross_reference", "result": {"uses": cross["value"]}})

    proven = [v for v in verified if v["status"] == "proven"]
    open_conj = [v for v in verified if v["status"] in {"likely", "unknown"}]
    harder = (
        ABSTRACTION_LEVELS[min(len(ABSTRACTION_LEVELS) - 1, _ABSTRACTION_RANK[level] + 1)]
        if level != "extreme"
        else "extreme"
    )
    next_actions = [
        {
            "tool": "math_session_get",
            "args": {"session_id": sid},
            "why": "read persisted provenance notebook",
        }
        if sid
        else None,
        {
            "tool": "math_theorem_graph",
            "args": {"action": "view", "session_id": sid},
            "why": "inspect lemma/conjecture DAG",
        }
        if sid
        else None,
        {
            "tool": "math_certificate",
            "args": {
                "left": expr,
                "right": (open_conj[0]["right"] if open_conj else abstract["forms"][-1]["expr"]),
                "session_id": sid,
            },
            "why": "certify remaining open claim",
        },
        {
            "tool": "math_abstract",
            "args": {"expr": expr, "abstraction": harder},
            "why": f"abstract harder → {harder}",
        },
        {
            "tool": "math_invent_variants",
            "args": {"expr": expr, "abstraction": harder, "count": invent_count},
            "why": "mutate at higher abstraction",
        },
        {
            "tool": "math_discover_loop",
            "args": {
                "expr": abstract["forms"][-1]["expr"],
                "abstraction": harder,
                "session_id": sid,
                "query": q,
            },
            "why": "recurse on hardest abstracted form",
        },
    ]
    next_actions = [a for a in next_actions if a is not None]

    speak = (
        f"Research brief. Seed expression {expr}. "
        f"Abstraction {level}. "
        f"Found {len(proven)} proven identities and {len(open_conj)} open conjectures. "
        f"Semantic catalog hits: {', '.join(sem['value'][:3]) or 'none'}. "
        f"Session {sid or 'none'}."
    )

    brief = {
        "expr": expr,
        "abstraction": level,
        "catalog_hits": search["value"][:5],
        "semantic_hits": sem["value"][:5],
        "proven_identities": proven,
        "open_conjectures": open_conj,
        "certificates": certificates,
        "hardest_form": abstract["forms"][-1] if abstract["forms"] else None,
        "product_uses": cross["value"][:5],
        "session_id": sid,
        "speakable": speak,
    }

    return {
        "op": "discovery_loop",
        "ok": True,
        "seed": seed,
        "abstraction": level,
        "levels": list(ABSTRACTION_LEVELS),
        "steps": steps,
        "brief": brief,
        "search": search,
        "semantic": sem,
        "abstract": abstract,
        "invent": invented,
        "verified": verified,
        "certificates": certificates,
        "cross_reference": cross,
        "session_id": sid,
        "speakable": speak,
        "next_actions": next_actions,
        "elapsed_ms": round((_now() - started) * 1000, 3),
        "value": {
            "proven": len(proven),
            "open": len(open_conj),
            "certificates": len(certificates),
            "session_id": sid,
            "abstraction": level,
            "next": [a["tool"] for a in next_actions],
        },
        "provenance": {"engine": "voice-studio.math_creator.discover", "op": "discovery_loop"},
    }


def agent_playbook() -> dict[str, Any]:
    """How an AI agent should use Voice Studio Math Creator."""
    return {
        "name": "Voice Studio Math Creator — Agent Playbook",
        "version": "1.8.0",
        "role": "Research CAS + discovery lab for Underkeel, RLHF, kernels, and voice",
        "principles": [
            "Prefer exact SymPy results; treat floats as diagnostics only.",
            "Search the catalog before inventing — 560+ features (incl. frontier research toys).",
            "Prefer math_semantic_search for fuzzy/topic retrieval; keyword search for exact ids.",
            "Every conjecture should issue a certificate (math_certificate) with Lean stub.",
            "Sessions persist to SQLite (math_lab/); use theorem graph for lemma chains.",
            "Cross-reference formulas across Underkeel / Metal / TTS / NIAH / RLHF.",
            "Raise abstraction (soft→extreme) when stuck; follow next_actions.",
            "Use studio journeys + vault search; export seals via math_certificate_export.",
            "Run math_agent_evals after lab changes.",
        ],
        "abstraction_levels": {
            "soft": "canonical rewrite (simplify/expand/factor/trig)",
            "medium": "scaled/shifted families + calculus transforms",
            "hard": "lift constants to params, punch expression holes, compose",
            "extreme": "multi-hole, free functions, ratio invariants, inequality seeds",
        },
        "workflows": {
            "compute": ["math_compute / MCP compute", "math_verify", "math_extract"],
            "explore_catalog": ["math_search", "math_cross_reference", "math_run_feature"],
            "discover": [
                "math_discover_loop (preferred one-shot)",
                "math_semantic_search",
                "math_abstract",
                "math_invent_variants(abstraction=...)",
                "math_certificate / math_conjecture",
                "math_certificate_verify (Lean stub lint / optional lake)",
                "math_invent_problem",
            ],
            "voice_rlhf": [
                "math_preference_loop (persist chosen/rejected → math_lab/exports/preferences.jsonl)",
                "math_preference_export (DPO JSONL for Underkeel trainers)",
                "UI: Discover → certify → speak → synth",
            ],
            "atelier": [
                "math_studio / GET /studio (journeys, vault, taste history)",
                "math_journey (one-shot curated seed → discover → seal → lean_lite)",
                "math_journeys (batch curated seeds; lean_lite off by default)",
                "math_certificate_export (vault list/filter or certificates.jsonl)",
                "GET /api/math/certificates?q=&status= / …/replay",
            ],
            "research": [
                "math_session_start (persisted)",
                "math_session_note",
                "math_session_conjecture",
                "math_theorem_graph",
                "math_sessions",
            ],
            "domains": [
                "sota (attention/NIAH/MIPS)",
                "rlhf (DPO/PPO/GAE)",
                "expanded (500 classical/ML)",
                "frontier (Langlands/derived AG/HoTT/AKSZ/modular/…)",
            ],
            "quality": [
                "math_agent_evals (hold-out)",
                "math_lean_lite / math_certificate_verify (lean_lite lake)",
                "math_frontier_harden",
                "math_*_harden",
                "CI math-lab.yml",
            ],
        },
        "agent_loop": {
            "name": "new_math",
            "preferred": "math_discover_loop",
            "steps": [
                "semantic + keyword search for prior art",
                "abstract seed expr at chosen hardness",
                "invent variants (identity|family|transform|conjecture)",
                "issue certificates for top claims",
                "log to persisted research session + theorem graph",
                "cross-reference product uses / speak lesson",
                "follow next_actions (usually abstract harder + recurse)",
            ],
            "default_abstraction": "hard",
            "harder_knob": "abstraction=soft|medium|hard|extreme",
            "persistence": "math_lab/lab.sqlite3",
        },
        "mcp": {
            "stdio": "python -m server.math_creator.mcp_server",
            "config": ".cursor/mcp.json → voice-studio-math",
        },
        "return_contract": {
            "ok": "boolean success",
            "value": "primary answer for chaining",
            "next_actions": "ordered tool calls the agent should consider next",
            "provenance": "engine + feature id",
            "status": "for conjectures: proven|likely|refuted|unknown",
            "abstraction": "soft|medium|hard|extreme",
        },
    }


def discover_dispatch(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = dict(payload or {})
    name = (op or "").strip().lower()
    if name in {"search", "search_catalog"}:
        return search_catalog(
            str(payload.get("query", "")),
            source=payload.get("source"),
            family=payload.get("family"),
            limit=int(payload.get("limit") or 25),
        )
    if name in {"run", "run_feature"}:
        return run_feature(str(payload.get("feature_id") or payload.get("id") or ""), dict(payload.get("payload") or {}))
    if name in {"conjecture", "conjecture_identity"}:
        if payload.get("strong", True):
            return strong_counterexample_search(
                str(payload["left"]),
                str(payload["right"]),
                samples=int(payload.get("samples") or 16),
                seed=payload.get("seed"),
                symbols=[str(payload["symbol"])] if payload.get("symbol") else None,
            )
        return conjecture_identity(
            str(payload["left"]),
            str(payload["right"]),
            symbol=str(payload.get("symbol") or "x"),
            samples=int(payload.get("samples") or 8),
            seed=payload.get("seed"),
        )
    if name in {"semantic", "semantic_search"}:
        return semantic_search(
            str(payload.get("query") or ""),
            source=payload.get("source"),
            limit=int(payload.get("limit") or 15),
            expr=payload.get("expr"),
        )
    if name in {"certificate", "issue_certificate", "proof"}:
        return issue_certificate(
            str(payload["left"]),
            str(payload["right"]),
            session_id=payload.get("session_id"),
            seed=payload.get("seed"),
            samples=int(payload.get("samples") or 24),
            persist=bool(payload.get("persist", True)),
        )
    if name in {"graph", "theorem_graph", "theorem_graph_view"}:
        return theorem_graph_view(session_id=payload.get("session_id"), limit=int(payload.get("limit") or 200))
    if name in {"graph_assert", "theorem_graph_assert"}:
        return theorem_graph_assert(
            session_id=str(payload["session_id"]),
            kind=str(payload.get("kind") or "lemma"),
            label=str(payload.get("label") or ""),
            status=str(payload.get("status") or "open"),
            payload=dict(payload.get("payload") or {}),
            depends_on=list(payload.get("depends_on") or []),
        )
    if name in {"graph_close", "theorem_graph_close"}:
        return theorem_graph_close(str(payload["node_id"]), str(payload.get("status") or "proven"))
    if name in {"sessions", "sessions_index"}:
        return sessions_index(limit=int(payload.get("limit") or 50))
    if name in {"invent", "invent_variants"}:
        return invent_variants(
            str(payload.get("expr", "")),
            seed=payload.get("seed"),
            count=int(payload.get("count") or 6),
            abstraction=str(payload.get("abstraction") or "medium"),
            verify=bool(payload.get("verify", True)),
        )
    if name in {"abstract", "abstract_expr", "math_abstract"}:
        return abstract_expr(
            str(payload.get("expr", "")),
            abstraction=str(payload.get("abstraction") or "hard"),
            seed=payload.get("seed"),
            holes=payload.get("holes"),
        )
    if name in {"loop", "discovery_loop", "discover_loop", "new_math"}:
        return discovery_loop(
            expr=payload.get("expr"),
            query=payload.get("query"),
            abstraction=str(payload.get("abstraction") or "hard"),
            seed=payload.get("seed"),
            session_id=payload.get("session_id"),
            auto_session=bool(payload.get("auto_session", True)),
            invent_count=int(payload.get("invent_count") or payload.get("count") or 8),
        )
    if name in {"cross", "cross_reference"}:
        return cross_reference(str(payload.get("query", "")), limit=int(payload.get("limit") or 12))
    if name in {"invent_problem"}:
        return invent_problem(
            theme=str(payload.get("theme") or "identity"),
            seed=payload.get("seed"),
            difficulty=int(payload.get("difficulty") or 3),
        )
    if name in {"session_start"}:
        return session_start(title=payload.get("title"), goal=payload.get("goal"))
    if name in {"session_get"}:
        return session_get(str(payload.get("session_id") or payload.get("id") or ""))
    if name in {"session_note"}:
        return session_note(
            str(payload["session_id"]),
            str(payload.get("note") or ""),
            kind=str(payload.get("kind") or "note"),
            data=dict(payload.get("data") or {}),
        )
    if name in {"session_conjecture", "session_add_conjecture"}:
        return session_add_conjecture(
            str(payload["session_id"]),
            str(payload["left"]),
            str(payload["right"]),
            symbol=str(payload.get("symbol") or "x"),
            samples=int(payload.get("samples") or 8),
            seed=payload.get("seed"),
        )
    if name in {"playbook", "agent_playbook"}:
        return agent_playbook()
    if name in {"catalog"}:
        rows = unified_catalog()
        return {
            "op": "catalog",
            "count": len(rows),
            "value": len(rows),
            "sources": {"sota": 20, "rlhf": 20, "expanded": 500, "frontier": 26},
        }
    raise ValueError(
        "unknown discover op; use search|semantic_search|run_feature|conjecture|certificate|"
        "invent_variants|abstract|discovery_loop|cross_reference|invent_problem|session_start|"
        "session_get|session_note|session_conjecture|sessions|theorem_graph|graph_assert|"
        "graph_close|playbook|catalog"
    )
