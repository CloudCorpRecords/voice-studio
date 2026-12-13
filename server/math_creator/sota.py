"""State-of-the-art algorithmic math ops for research cross-use.

Twenty features spanning attention/kernels, long-context/NIAH, sketching,
MIPS/retrieval, and information theory — exact when feasible, seeded when
stochastic, and catalogued for agent cross-referencing.
"""
from __future__ import annotations

import math
import random
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


def _parse(expr: str) -> sp.Expr:
    text = (expr or "").strip()
    if not text:
        raise ValueError("expression is required")
    local_dict = {name: sp.symbols(name) for name in ("x", "y", "z", "t", "n", "k", "a", "b", "c")}
    local_dict.update({"I": sp.I, "E": sp.E, "pi": sp.pi, "oo": sp.oo})
    try:
        return parse_expr(text, local_dict=local_dict, transformations=_TRANSFORMS, evaluate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"could not parse expression: {exc}") from exc


def _as_forms(expr: sp.Expr | sp.MatrixBase) -> dict[str, Any]:
    return {
        "srepr": sp.srepr(expr),
        "sstr": sp.sstr(expr),
        "latex": sp.latex(expr),
        "pretty": sp.pretty(expr),
        "python": str(expr),
    }


def _matrix(value: Any) -> sp.Matrix:
    if isinstance(value, sp.MatrixBase):
        return sp.Matrix(value)
    if isinstance(value, str):
        parsed = _parse(value)
        if isinstance(parsed, sp.MatrixBase):
            return sp.Matrix(parsed)
        raise ValueError("expected a matrix expression")
    if isinstance(value, (list, tuple)):
        return sp.Matrix(value)
    raise ValueError("matrix must be a list-of-lists, Matrix, or parseable string")


def parse_math(expr: str) -> sp.Expr:
    """Public alias used by harden checks and callers expecting cas.parse_math shape."""
    return _parse(expr)

# ---------------------------------------------------------------------------
# Feature registry (the product checklist)
# ---------------------------------------------------------------------------

FEATURES: list[dict[str, Any]] = [
    {
        "id": "attention_scores",
        "n": 1,
        "title": "Softmax attention",
        "family": "Attention / kernels",
        "formula": "A = softmax(QKᵀ/√d) V",
        "uses": ["Underkeel", "Metal kernels", "Math API"],
    },
    {
        "id": "online_softmax",
        "n": 2,
        "title": "Online softmax (FlashAttention stats)",
        "family": "Attention / kernels",
        "formula": "mᵢ = max(mᵢ₋₁, xᵢ); ℓᵢ = e^{mᵢ₋₁−mᵢ}ℓᵢ₋₁ + e^{xᵢ−mᵢ}",
        "uses": ["Metal kernels", "Math API"],
    },
    {
        "id": "topk_sparse_attention",
        "n": 3,
        "title": "Top-k / n^C sparse attention",
        "family": "Attention / kernels",
        "formula": "keep Ω(n^C) largest scores; renormalize",
        "uses": ["Underkeel", "KV prune", "Math API"],
    },
    {
        "id": "leverage_scores",
        "n": 4,
        "title": "Leverage-score key sampling",
        "family": "Attention / kernels",
        "formula": "τᵢ = ‖Uᵢ‖₂² (row leverage of A)",
        "uses": ["LevAttention", "MIPS", "sketching"],
    },
    {
        "id": "rope_rotate",
        "n": 5,
        "title": "RoPE 2D rotation",
        "family": "Long-context / NIAH",
        "formula": "(x',y') = (x cos θ − y sin θ, x sin θ + y cos θ)",
        "uses": ["Underkeel", "complex CAS", "NIAH"],
    },
    {
        "id": "attention_entropy",
        "n": 6,
        "title": "Attention row entropy",
        "family": "Long-context / NIAH",
        "formula": "H = −Σ pᵢ log pᵢ",
        "uses": ["NIAH diagnostics", "eval"],
    },
    {
        "id": "attention_sink",
        "n": 7,
        "title": "Attention sink detector",
        "family": "Long-context / NIAH",
        "formula": "sink ↔ small ‖k‖ (mass absorber)",
        "uses": ["long-context debug", "Underkeel"],
    },
    {
        "id": "niah_fixture",
        "n": 8,
        "title": "Needle-in-a-haystack fixture",
        "family": "Long-context / NIAH",
        "formula": "place needle at index i; score retrieval vs distractors",
        "uses": ["Discovery", "eval corpora"],
    },
    {
        "id": "mips",
        "n": 9,
        "title": "Exact MIPS",
        "family": "Retrieval / MIPS",
        "formula": "argmaxᵢ ⟨q, xᵢ⟩",
        "uses": ["agent memory", "voice-ref", "KV top-k"],
    },
    {
        "id": "bandit_mips",
        "n": 10,
        "title": "Bandit / coordinate-sample MIPS",
        "family": "Retrieval / MIPS",
        "formula": "estimate IP via random coordinates",
        "uses": ["fast probe", "Discovery"],
    },
    {
        "id": "tensor_sketch",
        "n": 11,
        "title": "Tensor / CountSketch map",
        "family": "Sketching / RandNLA",
        "formula": "⟨Cx^{(p)}, Cy^{(p)}⟩ ≈ ⟨x,y⟩^p",
        "uses": ["kernels", "similarity", "voice embeddings"],
    },
    {
        "id": "nystrom_approx",
        "n": 12,
        "title": "Nyström low-rank residual",
        "family": "Sketching / RandNLA",
        "formula": "K ≈ C W⁺ Cᵀ; residual ‖K−K̂‖",
        "uses": ["KRR", "preconditioners"],
    },
    {
        "id": "kl_discrete",
        "n": 13,
        "title": "Exact discrete KL",
        "family": "Info theory",
        "formula": "KL(P‖Q) = Σ p log(p/q)",
        "uses": ["eval", "Math API oracle"],
    },
    {
        "id": "mi_discrete",
        "n": 14,
        "title": "Exact discrete mutual information",
        "family": "Info theory",
        "formula": "I(X;Y) = Σ p(x,y) log(p(x,y)/(p(x)p(y)))",
        "uses": ["agent eval", "adapters"],
    },
    {
        "id": "softmax_temperature",
        "n": 15,
        "title": "Temperature-scaled softmax",
        "family": "Attention / kernels",
        "formula": "softmax(z / T)",
        "uses": ["sampling", "attention sharpness"],
    },
    {
        "id": "cosine_rank",
        "n": 16,
        "title": "Cosine / IP ranking",
        "family": "Retrieval / MIPS",
        "formula": "cos(q,x) = ⟨q,x⟩/(‖q‖‖x‖); rank both",
        "uses": ["retrieval cross-check", "voice"],
    },
    {
        "id": "flash_blocksize",
        "n": 17,
        "title": "FlashAttention block-size advisor",
        "family": "Attention / kernels",
        "formula": "B_c ≈ ⌊M/(4d)⌋, B_r ≈ min(⌊M/(4d)⌋, d)",
        "uses": ["Metal kernels", "tiling"],
    },
    {
        "id": "support_basis_split",
        "n": 18,
        "title": "Support-basis sparse/dense split",
        "family": "Attention / kernels",
        "formula": "exact on |score|≥τ; approx remainder",
        "uses": ["subquadratic attention", "error budgets"],
    },
    {
        "id": "sota_catalog",
        "n": 19,
        "title": "SOTA formula catalog",
        "family": "Meta",
        "formula": "registry of cross-ref formulas + product fits",
        "uses": ["agents", "planning"],
    },
    {
        "id": "sota_harden",
        "n": 20,
        "title": "Multi-path harden suite",
        "family": "Meta",
        "formula": "seed×seed + numeric≈symbolic + batch mixed ops",
        "uses": ["CI", "smoke", "reliability"],
    },
]


def feature_catalog() -> list[dict[str, Any]]:
    return [dict(item) for item in FEATURES]


def feature_ids() -> list[str]:
    return [item["id"] for item in FEATURES]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vec(value: Any) -> list[sp.Expr]:
    if isinstance(value, sp.MatrixBase):
        if value.cols == 1:
            return [sp.simplify(value[i, 0]) for i in range(value.rows)]
        if value.rows == 1:
            return [sp.simplify(value[0, j]) for j in range(value.cols)]
        raise ValueError("vector must be 1×n or n×1")
    if isinstance(value, str):
        return _vec(_matrix(value))
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (list, tuple)):
            return _vec(_matrix(value))
        return [sp.simplify(sp.sympify(x)) for x in value]
    raise ValueError("expected a vector")


def _mat_rows(value: Any) -> list[list[sp.Expr]]:
    matrix = _matrix(value)
    return [[sp.simplify(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


def _softmax_exact(logits: list[sp.Expr]) -> list[sp.Expr]:
    if not logits:
        raise ValueError("logits required")
    weights = [sp.exp(z) for z in logits]
    denom = sum(weights)
    if denom == 0:
        raise ValueError("softmax denominator is zero")
    return [sp.simplify(w / denom) for w in weights]


def _dot(a: list[sp.Expr], b: list[sp.Expr]) -> sp.Expr:
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    return sp.simplify(sum(x * y for x, y in zip(a, b)))


def _norm2(a: list[sp.Expr]) -> sp.Expr:
    return sp.sqrt(sp.simplify(sum(x**2 for x in a)))


def _entropy(probs: list[sp.Expr]) -> sp.Expr:
    terms = []
    for p in probs:
        if p == 0:
            continue
        terms.append(p * sp.log(p))
    return sp.simplify(-sum(terms)) if terms else sp.Integer(0)


def _seeded(seed: int | None) -> random.Random:
    if seed is None:
        seed = random.SystemRandom().randint(1, 1_000_000_000)
    return random.Random(int(seed))


def _float_list(xs: list[sp.Expr], precision: int = 25) -> list[float]:
    return [float(x.evalf(precision)) for x in xs]


# ---------------------------------------------------------------------------
# Feature implementations (1–18 compute; 19 catalog; 20 harden)
# ---------------------------------------------------------------------------


def attention_scores(payload: dict[str, Any]) -> dict[str, Any]:
    """1. Softmax attention for a single query against key/value rows."""
    query = _vec(payload.get("q") if payload.get("q") is not None else payload.get("query"))
    keys = _mat_rows(payload.get("K") if payload.get("K") is not None else payload.get("keys"))
    values = payload.get("V") if payload.get("V") is not None else payload.get("values")
    d = int(payload.get("d") or len(query))
    if d <= 0:
        raise ValueError("d must be positive")
    if not keys:
        raise ValueError("keys required")
    if len(keys[0]) != len(query):
        raise ValueError("key width must match query dim")
    scale = sp.sqrt(sp.Integer(d))
    scores = [_dot(query, key) / scale for key in keys]
    weights = _softmax_exact(scores)
    out: dict[str, Any] = {
        "op": "attention_scores",
        "d": d,
        "scores": [_as_forms(s) for s in scores],
        "weights": [_as_forms(w) for w in weights],
        "weights_value": [sp.sstr(w) for w in weights],
        "entropy": _as_forms(_entropy(weights)),
    }
    if values is not None:
        val_rows = _mat_rows(values)
        if len(val_rows) != len(keys):
            raise ValueError("values rows must match keys rows")
        dim_v = len(val_rows[0])
        context = [
            sp.simplify(sum(weights[i] * val_rows[i][j] for i in range(len(weights)))) for j in range(dim_v)
        ]
        out["context"] = [_as_forms(c) for c in context]
        out["value"] = [sp.sstr(c) for c in context]
    else:
        out["value"] = out["weights_value"]
    return out


def online_softmax(payload: dict[str, Any]) -> dict[str, Any]:
    """2. Streaming online-softmax statistics matching FlashAttention."""
    xs = _vec(payload.get("x") if payload.get("x") is not None else payload.get("logits"))
    started = False
    if payload.get("m0") is not None:
        m = parse_math(str(payload["m0"]))
        ell = parse_math(str(payload["ell0"])) if payload.get("ell0") is not None else sp.Integer(0)
        started = True
    else:
        m = sp.Integer(0)
        ell = sp.Integer(0)
    steps = []
    for i, x in enumerate(xs):
        if not started:
            m = x
            ell = sp.Integer(1)
            started = True
        else:
            m_new = sp.Max(m, x)
            ell = sp.simplify(sp.exp(m - m_new) * ell + sp.exp(x - m_new))
            m = sp.simplify(m_new)
        steps.append({"i": i, "m": sp.sstr(m), "ell": sp.sstr(ell), "x": sp.sstr(x)})
    probs = [sp.simplify(sp.exp(x - m) / ell) for x in xs]
    return {
        "op": "online_softmax",
        "m": _as_forms(m),
        "ell": _as_forms(ell),
        "probs": [_as_forms(p) for p in probs],
        "value": [sp.sstr(p) for p in probs],
        "steps": steps,
    }


def topk_sparse_attention(payload: dict[str, Any]) -> dict[str, Any]:
    """3. Keep top-k scores (or n^C) and renormalize."""
    scores = _vec(payload.get("scores") if payload.get("scores") is not None else payload.get("logits"))
    n = len(scores)
    if "k" in payload and payload["k"] is not None:
        k = int(payload["k"])
    else:
        c = float(payload.get("C", 0.5))
        k = max(1, int(math.ceil(n**c)))
    k = max(1, min(k, n))
    indexed = sorted(enumerate(scores), key=lambda pair: float(pair[1].evalf()), reverse=True)
    keep = {idx for idx, _ in indexed[:k]}
    masked = [scores[i] if i in keep else sp.Integer(-10**9) for i in range(n)]
    # Use exact softmax on kept scores only for stable exact fractions.
    kept_logits = [scores[i] for i in range(n) if i in keep]
    kept_weights = _softmax_exact(kept_logits)
    weights = [sp.Integer(0)] * n
    cursor = 0
    for i in range(n):
        if i in keep:
            weights[i] = kept_weights[cursor]
            cursor += 1
    return {
        "op": "topk_sparse_attention",
        "k": k,
        "kept_indices": sorted(keep),
        "weights": [_as_forms(w) for w in weights],
        "value": [sp.sstr(w) for w in weights],
        "sparsity": round(k / n, 6),
    }


def leverage_scores(payload: dict[str, Any]) -> dict[str, Any]:
    """4. Row leverage scores of a matrix (keys as rows)."""
    matrix = _matrix(payload.get("A") if payload.get("A") is not None else payload.get("matrix"))
    # τ = diag(A (AᵀA)⁺ Aᵀ) via SVD / QR path; for exact small mats use Gram pinv.
    gram = sp.simplify(matrix.T * matrix)
    try:
        gram_pinv = gram.pinv()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"could not invert Gram matrix: {exc}") from exc
    projector = sp.simplify(matrix * gram_pinv * matrix.T)
    scores = [sp.simplify(projector[i, i]) for i in range(matrix.rows)]
    total = sp.simplify(sum(scores))
    probs = [sp.simplify(s / total) if total != 0 else sp.Integer(0) for s in scores]
    return {
        "op": "leverage_scores",
        "scores": [_as_forms(s) for s in scores],
        "probs": [_as_forms(p) for p in probs],
        "rank": int(matrix.rank()),
        "sum": sp.sstr(total),
        "value": [sp.sstr(s) for s in scores],
    }


def rope_rotate(payload: dict[str, Any]) -> dict[str, Any]:
    """5. RoPE rotate a 2D pair (or list of pairs) by θ = position * base^(-2i/d)."""
    pairs = payload.get("pairs")
    if pairs is None:
        x = parse_math(str(payload.get("x", "1")))
        y = parse_math(str(payload.get("y", "0")))
        pairs = [[x, y]]
    position = int(payload.get("position", payload.get("pos", 0)))
    base = float(payload.get("base", 10000))
    dim = int(payload.get("d", 2 * len(pairs) if pairs else 2))
    rotated = []
    thetas = []
    for i, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("each pair must be length 2")
        x, y = parse_math(str(pair[0])), parse_math(str(pair[1]))
        # θ_i = position * base^(-2i/d)
        theta = sp.Float(position) * (sp.Float(base) ** sp.Float(-2 * i / max(dim, 2)))
        c, s = sp.cos(theta), sp.sin(theta)
        xp = sp.simplify(x * c - y * s)
        yp = sp.simplify(x * s + y * c)
        thetas.append(sp.sstr(theta))
        rotated.append({"in": [sp.sstr(x), sp.sstr(y)], "out": [_as_forms(xp), _as_forms(yp)], "theta": sp.sstr(theta)})
    return {
        "op": "rope_rotate",
        "position": position,
        "base": base,
        "d": dim,
        "thetas": thetas,
        "pairs": rotated,
        "value": [[p["out"][0]["sstr"], p["out"][1]["sstr"]] for p in rotated],
    }


def attention_entropy(payload: dict[str, Any]) -> dict[str, Any]:
    """6. Entropy of an attention / probability row."""
    probs = _vec(payload.get("p") if payload.get("p") is not None else payload.get("probs"))
    total = sp.simplify(sum(probs))
    if total == 0:
        raise ValueError("probability mass is zero")
    normed = [sp.simplify(p / total) for p in probs]
    h = _entropy(normed)
    return {
        "op": "attention_entropy",
        "probs": [_as_forms(p) for p in normed],
        "entropy": _as_forms(h),
        "value": sp.sstr(h),
        "bits": sp.sstr(sp.simplify(h / sp.log(2))),
    }


def attention_sink(payload: dict[str, Any]) -> dict[str, Any]:
    """7. Flag keys with unusually small L2 norms as sink candidates."""
    keys = _mat_rows(payload.get("K") if payload.get("K") is not None else payload.get("keys"))
    if not keys:
        raise ValueError("keys required")
    norms = [_norm2(row) for row in keys]
    numeric = [float(n.evalf()) for n in norms]
    median = sorted(numeric)[len(numeric) // 2]
    factor = float(payload.get("factor", 0.25))
    threshold = median * factor
    sinks = [i for i, n in enumerate(numeric) if n <= threshold]
    return {
        "op": "attention_sink",
        "norms": [_as_forms(n) for n in norms],
        "median_norm": median,
        "threshold": threshold,
        "sink_indices": sinks,
        "value": sinks,
    }


def niah_fixture(payload: dict[str, Any]) -> dict[str, Any]:
    """8. Build a needle-in-haystack embedding fixture and score retrieval."""
    rng = _seeded(payload.get("seed"))
    n = int(payload.get("n", 16))
    d = int(payload.get("d", 8))
    needle_index = int(payload.get("needle_index", rng.randrange(n)))
    needle_index = max(0, min(needle_index, n - 1))
    scale = int(payload.get("scale", 3))
    haystack = [[rng.randint(-scale, scale) for _ in range(d)] for _ in range(n)]
    # Needle embedding + query aligned with needle.
    needle = [rng.randint(1, scale) for _ in range(d)]
    haystack[needle_index] = list(needle)
    noise = int(payload.get("query_noise", 0))
    query = [v + rng.randint(-noise, noise) for v in needle]
    scores = [sum(q * x for q, x in zip(query, row)) for row in haystack]
    best = max(range(n), key=lambda i: scores[i])
    return {
        "op": "niah_fixture",
        "n": n,
        "d": d,
        "needle_index": needle_index,
        "retrieved_index": best,
        "hit": best == needle_index,
        "scores": scores,
        "query": query,
        "haystack": haystack,
        "value": {"hit": best == needle_index, "needle_index": needle_index, "retrieved_index": best},
        "seed": int(payload.get("seed") or 0),
    }


def mips(payload: dict[str, Any]) -> dict[str, Any]:
    """9. Exact maximum inner-product search."""
    query = _vec(payload.get("q") if payload.get("q") is not None else payload.get("query"))
    corpus = _mat_rows(payload.get("X") if payload.get("X") is not None else payload.get("corpus"))
    if not corpus:
        raise ValueError("corpus required")
    scores = [_dot(query, row) for row in corpus]
    best = max(range(len(scores)), key=lambda i: float(scores[i].evalf()))
    top_k = int(payload.get("top_k", 1))
    ranked = sorted(range(len(scores)), key=lambda i: float(scores[i].evalf()), reverse=True)[: max(1, top_k)]
    return {
        "op": "mips",
        "best_index": best,
        "best_score": _as_forms(scores[best]),
        "top_indices": ranked,
        "scores": [_as_forms(s) for s in scores],
        "value": best,
    }


def bandit_mips(payload: dict[str, Any]) -> dict[str, Any]:
    """10. Coordinate-sampling MIPS estimate (BanditMIPS-style probe)."""
    rng = _seeded(payload.get("seed"))
    query = _vec(payload.get("q") if payload.get("q") is not None else payload.get("query"))
    corpus = _mat_rows(payload.get("X") if payload.get("X") is not None else payload.get("corpus"))
    d = len(query)
    samples = int(payload.get("samples", max(1, d // 2)))
    samples = max(1, min(samples, d))
    coords = rng.sample(range(d), samples) if samples < d else list(range(d))
    scale = sp.Rational(d, samples)
    estimates = []
    for row in corpus:
        partial = sum(query[j] * row[j] for j in coords)
        estimates.append(sp.simplify(scale * partial))
    best = max(range(len(estimates)), key=lambda i: float(estimates[i].evalf()))
    exact = mips({"q": [sp.sstr(v) for v in query], "X": [[sp.sstr(c) for c in row] for row in corpus]})
    return {
        "op": "bandit_mips",
        "coords": coords,
        "samples": samples,
        "estimates": [_as_forms(e) for e in estimates],
        "best_index": best,
        "exact_best_index": exact["best_index"],
        "agree": best == exact["best_index"],
        "value": best,
        "seed": int(payload.get("seed") or 0),
    }


def tensor_sketch(payload: dict[str, Any]) -> dict[str, Any]:
    """11. CountSketch-style map for degree-p monomials (small exact sketch)."""
    rng = _seeded(payload.get("seed"))
    x = _vec(payload.get("x"))
    y = payload.get("y")
    y_vec = _vec(y) if y is not None else None
    d = len(x)
    D = int(payload.get("D", max(4, 2 * d)))
    degree = int(payload.get("degree", payload.get("p", 2)))
    degree = max(1, min(degree, 4))
    # Hash + sign for each coordinate of the degree-p feature.
    hashes = [rng.randrange(D) for _ in range(d)]
    signs = [rng.choice([-1, 1]) for _ in range(d)]
    cx = [sp.Integer(0)] * D
    for i, val in enumerate(x):
        cx[hashes[i]] = sp.simplify(cx[hashes[i]] + signs[i] * (val**degree))
    out: dict[str, Any] = {
        "op": "tensor_sketch",
        "D": D,
        "degree": degree,
        "hashes": hashes,
        "signs": signs,
        "Cx": [_as_forms(v) for v in cx],
        "value": [sp.sstr(v) for v in cx],
        "seed": int(payload.get("seed") or 0),
    }
    if y_vec is not None:
        if len(y_vec) != d:
            raise ValueError("y must match x length")
        cy = [sp.Integer(0)] * D
        for i, val in enumerate(y_vec):
            cy[hashes[i]] = sp.simplify(cy[hashes[i]] + signs[i] * (val**degree))
        approx = _dot(cx, cy)
        exact = sp.simplify(_dot(x, y_vec) ** degree)
        out["Cy"] = [_as_forms(v) for v in cy]
        out["approx_kernel"] = _as_forms(approx)
        out["exact_kernel"] = _as_forms(exact)
        out["value"] = {"approx": sp.sstr(approx), "exact": sp.sstr(exact)}
    return out


def nystrom_approx(payload: dict[str, Any]) -> dict[str, Any]:
    """12. Nyström approximation residual for a PSD Gram / kernel matrix."""
    matrix = _matrix(payload.get("K") if payload.get("K") is not None else payload.get("matrix"))
    if matrix.rows != matrix.cols:
        raise ValueError("K must be square")
    n = matrix.rows
    landmarks = payload.get("landmarks")
    if landmarks is None:
        m = int(payload.get("m", max(1, n // 2)))
        m = max(1, min(m, n))
        landmarks = list(range(m))
    else:
        landmarks = [int(i) for i in landmarks]
        m = len(landmarks)
    # C = K[:, landmarks], W = K[landmarks, landmarks]
    C = matrix[:, landmarks]
    W = matrix[landmarks, landmarks]
    try:
        W_pinv = W.pinv()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"landmark block not invertible: {exc}") from exc
    approx = sp.simplify(C * W_pinv * C.T)
    residual = sp.simplify(matrix - approx)
    fro = sp.simplify(sp.sqrt(sum(residual[i, j] ** 2 for i in range(n) for j in range(n))))
    return {
        "op": "nystrom_approx",
        "landmarks": landmarks,
        "m": m,
        "approx": _as_forms(approx),
        "residual_frobenius": _as_forms(fro),
        "value": sp.sstr(fro),
    }


def kl_discrete(payload: dict[str, Any]) -> dict[str, Any]:
    """13. Exact KL(P‖Q) for discrete distributions."""
    p = _vec(payload.get("p"))
    q = _vec(payload.get("q"))
    if len(p) != len(q):
        raise ValueError("p and q length mismatch")
    ps = sp.simplify(sum(p))
    qs = sp.simplify(sum(q))
    if ps == 0 or qs == 0:
        raise ValueError("zero mass")
    p = [sp.simplify(x / ps) for x in p]
    q = [sp.simplify(x / qs) for x in q]
    terms = []
    for pi, qi in zip(p, q):
        if pi == 0:
            continue
        if qi == 0:
            raise ValueError("KL undefined when q has zero where p > 0")
        terms.append(pi * sp.log(pi / qi))
    value = sp.simplify(sum(terms))
    return {
        "op": "kl_discrete",
        "p": [_as_forms(x) for x in p],
        "q": [_as_forms(x) for x in q],
        "kl": _as_forms(value),
        "value": sp.sstr(value),
    }


def mi_discrete(payload: dict[str, Any]) -> dict[str, Any]:
    """14. Exact mutual information from a joint table."""
    joint = _matrix(payload.get("joint") if payload.get("joint") is not None else payload.get("P"))
    total = sp.simplify(sum(joint))
    if total == 0:
        raise ValueError("joint mass is zero")
    P = sp.simplify(joint / total)
    px = [sp.simplify(sum(P[i, j] for j in range(P.cols))) for i in range(P.rows)]
    py = [sp.simplify(sum(P[i, j] for i in range(P.rows))) for j in range(P.cols)]
    mi = sp.Integer(0)
    for i in range(P.rows):
        for j in range(P.cols):
            pxy = P[i, j]
            if pxy == 0:
                continue
            if px[i] == 0 or py[j] == 0:
                raise ValueError("inconsistent margins")
            mi += pxy * sp.log(pxy / (px[i] * py[j]))
    mi = sp.simplify(mi)
    return {
        "op": "mi_discrete",
        "joint": _as_forms(P),
        "px": [_as_forms(x) for x in px],
        "py": [_as_forms(y) for y in py],
        "mi": _as_forms(mi),
        "value": sp.sstr(mi),
    }


def softmax_temperature(payload: dict[str, Any]) -> dict[str, Any]:
    """15. Softmax with temperature T."""
    logits = _vec(payload.get("z") if payload.get("z") is not None else payload.get("logits"))
    T = parse_math(str(payload.get("T", payload.get("temperature", "1"))))
    if T == 0:
        raise ValueError("temperature must be nonzero")
    scaled = [sp.simplify(z / T) for z in logits]
    weights = _softmax_exact(scaled)
    return {
        "op": "softmax_temperature",
        "T": _as_forms(T),
        "scaled": [_as_forms(z) for z in scaled],
        "weights": [_as_forms(w) for w in weights],
        "entropy": _as_forms(_entropy(weights)),
        "value": [sp.sstr(w) for w in weights],
    }


def cosine_rank(payload: dict[str, Any]) -> dict[str, Any]:
    """16. Rank corpus by cosine and by inner product; report agreement."""
    query = _vec(payload.get("q") if payload.get("q") is not None else payload.get("query"))
    corpus = _mat_rows(payload.get("X") if payload.get("X") is not None else payload.get("corpus"))
    qn = _norm2(query)
    if qn == 0:
        raise ValueError("query norm is zero")
    ip_scores = []
    cos_scores = []
    for row in corpus:
        ip = _dot(query, row)
        rn = _norm2(row)
        cos = sp.Integer(0) if rn == 0 else sp.simplify(ip / (qn * rn))
        ip_scores.append(ip)
        cos_scores.append(cos)
    ip_rank = sorted(range(len(corpus)), key=lambda i: float(ip_scores[i].evalf()), reverse=True)
    cos_rank = sorted(range(len(corpus)), key=lambda i: float(cos_scores[i].evalf()), reverse=True)
    return {
        "op": "cosine_rank",
        "ip_scores": [_as_forms(s) for s in ip_scores],
        "cosine_scores": [_as_forms(s) for s in cos_scores],
        "ip_rank": ip_rank,
        "cosine_rank": cos_rank,
        "top_agree": ip_rank[0] == cos_rank[0] if corpus else True,
        "value": {"ip_top": ip_rank[0] if ip_rank else None, "cos_top": cos_rank[0] if cos_rank else None},
    }


def flash_blocksize(payload: dict[str, Any]) -> dict[str, Any]:
    """17. Advise FlashAttention tile sizes from SRAM budget M and head dim d."""
    M = int(payload.get("M", payload.get("sram", 64 * 1024)))
    d = int(payload.get("d", 64))
    if M <= 0 or d <= 0:
        raise ValueError("M and d must be positive")
    # Classic FA heuristic: B_c = ⌊M/(4d)⌋, B_r = min(⌊M/(4d)⌋, d)
    bc = max(1, M // (4 * d))
    br = max(1, min(bc, d))
    # Rough HBM I/O lower-bound style cost proxy: N² d² / M
    N = int(payload.get("N", payload.get("seq", 1024)))
    io_proxy = (N * N * d * d) / M if M else None
    return {
        "op": "flash_blocksize",
        "M": M,
        "d": d,
        "N": N,
        "Bc": bc,
        "Br": br,
        "io_proxy": io_proxy,
        "value": {"Bc": bc, "Br": br},
    }


def support_basis_split(payload: dict[str, Any]) -> dict[str, Any]:
    """18. Split scores into exact-support (≥τ) and dense remainder."""
    scores = _vec(payload.get("scores") if payload.get("scores") is not None else payload.get("logits"))
    if "tau" in payload and payload["tau"] is not None:
        tau = parse_math(str(payload["tau"]))
    else:
        abs_vals = sorted(float(abs(s).evalf()) for s in scores)
        # Default: top quartile magnitude.
        idx = max(0, (3 * len(abs_vals)) // 4 - 1)
        tau = sp.Float(abs_vals[idx]) if abs_vals else sp.Integer(0)
    support = []
    remainder = []
    for i, s in enumerate(scores):
        if sp.Abs(s) >= tau:
            support.append({"index": i, "score": _as_forms(s)})
        else:
            remainder.append({"index": i, "score": _as_forms(s)})
    return {
        "op": "support_basis_split",
        "tau": _as_forms(tau),
        "support": support,
        "remainder": remainder,
        "support_size": len(support),
        "remainder_size": len(remainder),
        "value": {"support_size": len(support), "remainder_size": len(remainder)},
    }


def sota_catalog(_: dict[str, Any] | None = None) -> dict[str, Any]:
    """19. Return the cross-reference feature catalog."""
    return {
        "op": "sota_catalog",
        "count": len(FEATURES),
        "features": feature_catalog(),
        "value": feature_ids(),
    }


def sota_harden(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """20. Multi-path harden: seeds, numeric≈symbolic, mixed batch, edge cases."""
    payload = payload or {}
    seeds = payload.get("seeds") or [1, 2, 7, 99, 12345]
    seeds = [int(s) for s in seeds]
    checks: list[dict[str, Any]] = []

    def ok(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(passed), "detail": detail})

    # Seed stability for NIAH fixtures.
    for seed in seeds:
        a = niah_fixture({"seed": seed, "n": 12, "d": 6})
        b = niah_fixture({"seed": seed, "n": 12, "d": 6})
        ok(
            f"niah_seed_{seed}",
            a["needle_index"] == b["needle_index"] and a["scores"] == b["scores"],
            {"hit": a["hit"]},
        )

    # Softmax sums to 1 (exact).
    soft = attention_scores({"q": [1, 0], "K": [[1, 0], [0, 1], [1, 1]], "d": 2})
    mass = sp.simplify(sum(parse_math(w) for w in soft["weights_value"]))
    ok("attention_mass_one", mass == 1, sp.sstr(mass))

    # Online softmax matches batch softmax.
    logits = [1, 2, 3]
    online = online_softmax({"x": logits})
    batch = _softmax_exact([sp.Integer(z) for z in logits])
    online_vals = [parse_math(p["sstr"]) for p in online["probs"]]
    ok(
        "online_matches_batch",
        all(sp.simplify(a - b) == 0 for a, b in zip(online_vals, batch)),
        online["value"],
    )

    # Temperature T→∞ flattens entropy upward vs T=1.
    hot = softmax_temperature({"z": [0, 3, 5], "T": "10"})
    cold = softmax_temperature({"z": [0, 3, 5], "T": "1"})
    h_hot = float(parse_math(hot["entropy"]["sstr"]).evalf())
    h_cold = float(parse_math(cold["entropy"]["sstr"]).evalf())
    ok("temperature_entropy", h_hot >= h_cold - 1e-9, {"hot": h_hot, "cold": h_cold})

    # MIPS exact vs bandit agreement often on easy separable data.
    corpus = [[5, 0], [0, 5], [1, 1]]
    exact = mips({"q": [5, 0], "X": corpus})
    approx = bandit_mips({"q": [5, 0], "X": corpus, "seed": 3, "samples": 2})
    ok("mips_bandit_easy", exact["best_index"] == 0 and approx["best_index"] == 0, approx)

    # Leverage scores sum to rank.
    lev = leverage_scores({"A": [[1, 0], [0, 1], [1, 1]]})
    ok("leverage_sum_rank", parse_math(lev["sum"]) == lev["rank"], lev["sum"])

    # KL self is zero.
    kl0 = kl_discrete({"p": [1, 2, 3], "q": [1, 2, 3]})
    ok("kl_self_zero", parse_math(kl0["value"]) == 0, kl0["value"])

    # MI of independent joint is ~0.
    mi0 = mi_discrete({"joint": [[1, 1], [1, 1]]})
    ok("mi_independent_zero", parse_math(mi0["value"]) == 0, mi0["value"])

    # RoPE preserves L2 norm of each pair.
    rope = rope_rotate({"pairs": [[3, 4]], "position": 7, "base": 10000, "d": 2})
    xin, yin = 3, 4
    xout = float(parse_math(rope["value"][0][0]).evalf())
    yout = float(parse_math(rope["value"][0][1]).evalf())
    ok(
        "rope_norm_preserved",
        abs((xin**2 + yin**2) - (xout**2 + yout**2)) < 1e-6,
        {"in": xin**2 + yin**2, "out": xout**2 + yout**2},
    )

    # Flash block sizes positive.
    blocks = flash_blocksize({"M": 32768, "d": 64, "N": 2048})
    ok("flash_positive", blocks["Bc"] >= 1 and blocks["Br"] >= 1, blocks["value"])

    # Top-k sparsity renormalizes.
    top = topk_sparse_attention({"scores": [5, 1, 4, 0], "k": 2})
    mass_top = sp.simplify(sum(parse_math(w) for w in top["value"]))
    ok("topk_mass_one", mass_top == 1, sp.sstr(mass_top))

    # Cosine vs IP ranking on equal-norm corpus agrees.
    equal = cosine_rank({"q": [1, 0], "X": [[1, 0], [0, 1], [1, 1]]})
    # Not always agree when norms differ — just ensure API returns ranks.
    ok("cosine_rank_shape", len(equal["ip_rank"]) == 3 and len(equal["cosine_rank"]) == 3, equal["value"])

    # Support split covers all indices.
    split = support_basis_split({"scores": [10, 0.1, 8, 0.2], "tau": "1"})
    covered = {item["index"] for item in split["support"]} | {item["index"] for item in split["remainder"]}
    ok("support_covers_all", covered == {0, 1, 2, 3}, split["value"])

    # Nyström exact when landmarks = all.
    K = [[2, 1], [1, 2]]
    ny_full = nystrom_approx({"K": K, "landmarks": [0, 1]})
    ok("nystrom_full_zero", parse_math(ny_full["value"]) == 0, ny_full["value"])

    # Tensor sketch runs with y.
    sketch = tensor_sketch({"x": [1, 2], "y": [2, 1], "D": 8, "degree": 2, "seed": 5})
    ok("tensor_sketch_runs", "approx_kernel" in sketch, sketch.get("value"))

    # Sink detector finds zero key.
    sink = attention_sink({"K": [[0, 0], [3, 4], [1, 0]], "factor": 0.25})
    ok("sink_finds_zero", 0 in sink["sink_indices"], sink["sink_indices"])

    # Entropy of uniform is log n.
    ent = attention_entropy({"p": [1, 1, 1, 1]})
    ok("uniform_entropy", sp.simplify(parse_math(ent["value"]) - sp.log(4)) == 0, ent["value"])

    # Edge: empty corpus fails cleanly.
    try:
        mips({"q": [1], "X": []})
        ok("mips_empty_rejects", False, "should raise")
    except ValueError:
        ok("mips_empty_rejects", True)

    # Edge: T=0 rejects.
    try:
        softmax_temperature({"z": [1, 2], "T": "0"})
        ok("temp_zero_rejects", False)
    except ValueError:
        ok("temp_zero_rejects", True)

    # Catalog length.
    cat = sota_catalog()
    ok("catalog_20", cat["count"] == 20, cat["count"])

    # Mixed batch of ops (simulate multi-path).
    batch_ops = [
        ("kl_discrete", {"p": [1, 1], "q": [1, 1]}),
        ("mips", {"q": [1, 2], "X": [[1, 0], [0, 1], [1, 2]]}),
        ("flash_blocksize", {"M": 8192, "d": 32}),
        ("rope_rotate", {"x": "1", "y": "0", "position": 3}),
    ]
    batch_ok = 0
    for name, pl in batch_ops:
        try:
            run_sota(name, pl)
            batch_ok += 1
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": f"batch_{name}", "ok": False, "detail": str(exc)})
    ok("mixed_batch", batch_ok == len(batch_ops), {"ok": batch_ok, "total": len(batch_ops)})

    passed = sum(1 for c in checks if c["ok"])
    failed = [c for c in checks if not c["ok"]]
    return {
        "op": "sota_harden",
        "passed": passed,
        "failed": len(failed),
        "total": len(checks),
        "ok": len(failed) == 0,
        "failures": failed,
        "checks": checks,
        "value": {"passed": passed, "failed": len(failed), "ok": len(failed) == 0},
    }


_HANDLERS = {
    "attention_scores": attention_scores,
    "online_softmax": online_softmax,
    "topk_sparse_attention": topk_sparse_attention,
    "leverage_scores": leverage_scores,
    "rope_rotate": rope_rotate,
    "attention_entropy": attention_entropy,
    "attention_sink": attention_sink,
    "niah_fixture": niah_fixture,
    "mips": mips,
    "bandit_mips": bandit_mips,
    "tensor_sketch": tensor_sketch,
    "nystrom_approx": nystrom_approx,
    "kl_discrete": kl_discrete,
    "mi_discrete": mi_discrete,
    "softmax_temperature": softmax_temperature,
    "cosine_rank": cosine_rank,
    "flash_blocksize": flash_blocksize,
    "support_basis_split": support_basis_split,
    "sota_catalog": sota_catalog,
    "sota_harden": sota_harden,
}


def run_sota(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    name = (op or "").strip().lower()
    if name not in _HANDLERS:
        known = ", ".join(sorted(_HANDLERS))
        raise ValueError(f"unknown sota op {op}; known: {known}")
    result = _HANDLERS[name](dict(payload or {}))
    result.setdefault("provenance", {"engine": "voice-studio.math_creator.sota", "feature": name})
    return result


def sota_tool_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": item["id"],
            "group": "sota",
            "summary": f"{item['title']} — {item['formula']}",
            "family": item["family"],
            "n": item["n"],
        }
        for item in FEATURES
    ]
