"""Semantic / structural catalog retrieval (token + AST features, no heavy ML deps)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import sympy as sp

from server.math_creator.cas import parse_math

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s]")


def _tokenize(text: str) -> Counter[str]:
    return Counter(tok.lower() for tok in _TOKEN_RE.findall(text or "") if tok.strip())


def _ast_features(expr_text: str) -> Counter[str]:
    feats: Counter[str] = Counter()
    try:
        expr = parse_math(expr_text)
    except Exception:
        return feats
    if not isinstance(expr, sp.Basic):
        return feats
    try:
        for node in sp.preorder_traversal(expr):
            if not isinstance(node, sp.Basic):
                continue
            feats[f"func:{type(node).__name__}"] += 1
            if getattr(node, "is_Symbol", False):
                feats[f"sym:{node.name}"] += 1
            if getattr(node, "is_Number", False):
                feats["num"] += 1
            if isinstance(node, sp.Pow):
                feats[f"pow:{sp.sstr(node.exp)}"] += 1
        feats[f"free:{len(expr.free_symbols)}"] += 1
    except Exception:
        return feats
    return feats


def latex_ish_to_ascii(formula: str) -> str:
    """Normalize catalog TeX/unicode formulas toward SymPy-parseable ASCII."""
    text = formula or ""
    repl = {
        "ᵀ": "T",
        "√": "sqrt",
        "−": "-",
        "·": "*",
        "×": "*",
        "Σ": "Sum",
        "π": "pi",
        "θ": "theta",
        "λ": "lambda",
        "β": "beta",
        "α": "alpha",
        "σ": "sigma",
        "∞": "oo",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "→": "->",
        "⇒": "=>",
        "≅": "=",
        "≈": "=",
        "∈": " in ",
        "⊂": " subset ",
        "∪": " union ",
        "∩": " intersect ",
        "⊕": "+",
        "⊗": "*",
        "⟨": "(",
        "⟩": ")",
        "\\frac": "/",
        "\\cdot": "*",
        "\\times": "*",
        "\\sqrt": "sqrt",
        "\\sum": "Sum",
        "\\prod": "Product",
        "\\left": "",
        "\\right": "",
        "\\," : " ",
        "\\;": " ",
        "\\sigma": "sigma",
        "\\alpha": "alpha",
        "\\beta": "beta",
        "\\gamma": "gamma",
        "\\delta": "delta",
        "\\theta": "theta",
        "\\lambda": "lambda",
        "\\mu": "mu",
        "\\pi": "pi",
        "\\phi": "phi",
        "\\omega": "omega",
        "{": "(",
        "}": ")",
        "^": "**",
        "_{": "_",
    }
    for a, b in repl.items():
        text = text.replace(a, b)
    text = re.sub(r"\\[a-zA-Z]+", " ", text)  # drop remaining TeX commands
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _features_for_row(row: dict[str, Any]) -> Counter[str]:
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("id", "title", "formula", "family", "question", "frontier", "source")
    )
    uses = " ".join(str(u) for u in (row.get("uses") or []))
    feats = _tokenize(f"{blob} {uses}")
    formula = str(row.get("formula") or "")
    cleaned = latex_ish_to_ascii(formula)
    feats.update(_tokenize(cleaned))
    # Attempt AST on short cleaned candidates / equality RHS.
    # Skip comma/tuple-ish forms — they trip SymPy Mul(Tuple) deprecations.
    for candidate in (cleaned, cleaned.split("=")[-1].strip() if "=" in cleaned else ""):
        if not candidate or len(candidate) > 100:
            continue
        if "," in candidate:
            continue
        trial = candidate.replace("^", "**")
        if not re.fullmatch(r"[0-9A-Za-z_+\-*/^()= <>]+", trial.replace("**", "^")):
            continue
        if any(ch in trial for ch in ("+", "*", "/", "(", "**")):
            feats.update(_ast_features(trial))
            break
    feats[f"source:{row.get('source')}"] += 2
    if row.get("family"):
        feats[f"family:{str(row.get('family')).lower()}"] += 2
    return feats


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    dot = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return float(dot / (na * nb))


_CACHE: dict[str, Any] = {"rows": None, "feats": None}


def _catalog_index() -> tuple[list[dict[str, Any]], list[Counter[str]]]:
    # Lazy import avoids circular dependency with discover.py
    from server.math_creator.discover import unified_catalog

    rows = unified_catalog()
    # rebuild if size changed
    if _CACHE["rows"] is not None and len(_CACHE["rows"]) == len(rows):
        return _CACHE["rows"], _CACHE["feats"]
    feats = [_features_for_row(r) for r in rows]
    _CACHE["rows"] = rows
    _CACHE["feats"] = feats
    return rows, feats


def semantic_search(
    query: str,
    *,
    source: str | None = None,
    limit: int = 15,
    expr: str | None = None,
) -> dict[str, Any]:
    """Rank catalog features by token+AST cosine similarity."""
    q = (query or "").strip()
    if not q and not expr:
        raise ValueError("query or expr is required")
    q_feats = _tokenize(q)
    if expr:
        q_feats.update(_ast_features(expr))
        q_feats.update(_tokenize(expr))
    rows, feats = _catalog_index()
    scored: list[tuple[float, dict[str, Any]]] = []
    for row, feat in zip(rows, feats):
        if source and row.get("source") != source:
            continue
        score = _cosine(q_feats, feat)
        if score <= 0:
            continue
        scored.append((score, row))
    scored.sort(key=lambda item: (-item[0], item[1].get("id") or ""))
    limit = max(1, min(int(limit), 50))
    hits = []
    for score, row in scored[:limit]:
        item = dict(row)
        item["score"] = round(score, 6)
        hits.append(item)
    return {
        "op": "semantic_search",
        "query": q,
        "expr": expr,
        "source": source,
        "count": len(hits),
        "hits": hits,
        "value": [h["id"] for h in hits],
        "method": "token+AST cosine",
    }


def invalidate_semantic_cache() -> None:
    _CACHE["rows"] = None
    _CACHE["feats"] = None
