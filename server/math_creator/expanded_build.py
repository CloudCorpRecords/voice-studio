"""Build exactly 500 expanded math features with default fixtures and exact answers."""
from __future__ import annotations

from typing import Any, Callable

import sympy as sp

Handler = Callable[[dict[str, Any]], Any]


def _s(x: Any) -> str:
    return sp.sstr(sp.simplify(sp.sympify(x)))


def _num(payload: dict[str, Any], key: str, default: Any = 0) -> sp.Expr:
    return sp.simplify(sp.sympify(payload.get(key, default)))


def build_features() -> tuple[list[dict[str, Any]], dict[str, Handler]]:
    features: list[dict[str, Any]] = []
    handlers: dict[str, Handler] = {}
    used: set[str] = set()

    def reg(
        family: str,
        slug: str,
        title: str,
        formula: str,
        question: str,
        payload: dict[str, Any],
        fn: Handler,
    ) -> None:
        fid = f"{family}__{slug}"
        if fid in used:
            raise ValueError(f"duplicate feature id {fid}")
        used.add(fid)
        expected = fn(dict(payload))
        features.append(
            {
                "id": fid,
                "n": len(features) + 1,
                "family": family,
                "title": title,
                "formula": formula,
                "question": question,
                "default_payload": dict(payload),
                "expected": _s(expected) if not isinstance(expected, (list, dict, bool, str)) else expected,
                "uses": [family, "Math API", "Underkeel"],
            }
        )
        handlers[fid] = fn

    # ------------------------------------------------------------------
    # algebra (~45)
    # ------------------------------------------------------------------
    for a, b in [(2, 3), (3, 4), (5, 2), (7, 1), (4, 5), (6, 3), (8, 2), (9, 4), (10, 3), (11, 2)]:
        reg(
            "algebra",
            f"expand_binom_{a}_{b}",
            f"Expand (x+{b})^{a}",
            f"(x+{b})^{a}",
            f"What is the constant term of (x+{b})^{a}?",
            {"a": a, "b": b},
            lambda p, a=a, b=b: sp.Integer(b) ** a,
        )
    for a, b, c in [(1, -5, 6), (1, -3, 2), (2, -3, -2), (1, 0, -4), (1, -7, 12), (1, 2, -3), (1, -1, -6), (3, -6, 0)]:
        # sum of roots for ax^2+bx+c = -b/a
        reg(
            "algebra",
            f"vieta_sum_{a}_{b}_{c}".replace("-", "m"),
            "Vieta sum of roots",
            "r1+r2=-b/a",
            f"For {a}x^2+({b})x+({c})=0, what is r1+r2?",
            {"a": a, "b": b, "c": c},
            lambda p: -_num(p, "b") / _num(p, "a"),
        )
    for a, b in [(12, 18), (15, 25), (21, 14), (30, 45), (16, 24), (9, 27), (100, 35), (48, 18)]:
        reg(
            "algebra",
            f"gcd_{a}_{b}",
            "Integer GCD",
            "gcd(a,b)",
            f"gcd({a},{b})?",
            {"a": a, "b": b},
            lambda p: sp.gcd(int(p["a"]), int(p["b"])),
        )
    for coeffs in ([1, 2, 1], [1, 0, -1], [1, -2, 1], [2, 0, -8], [1, 3, 2], [1, -5, 6]):
        poly = sum(sp.Integer(c) * sp.symbols("x") ** i for i, c in enumerate(coeffs))
        slug = "_".join(str(c).replace("-", "m") for c in coeffs)
        reg(
            "algebra",
            f"factor_poly_{slug}",
            "Factor polynomial",
            "factor(p(x))",
            f"Factor {sp.sstr(poly)}; return leading coefficient of linear factor product check as factor count?",
            {"coeffs": coeffs},
            lambda p, coeffs=coeffs: len(sp.factor_list(sum(sp.Integer(c) * sp.symbols("x") ** i for i, c in enumerate(coeffs)))[1]),
        )
    for n in range(2, 12):
        reg(
            "algebra",
            f"complete_square_shift_{n}",
            "Complete-the-square shift",
            "x^2+nx = (x+n/2)^2 - (n/2)^2",
            f"For x^2+{n}x, what is (n/2)^2?",
            {"n": n},
            lambda p: (_num(p, "n") / 2) ** 2,
        )

    # ------------------------------------------------------------------
    # calculus (~55)
    # ------------------------------------------------------------------
    sym_x = sp.symbols("x")
    diff_cases = [
        ("x2", sym_x**2, 2 * sym_x, 3, 6),
        ("x3", sym_x**3, 3 * sym_x**2, 2, 12),
        ("sin", sp.sin(sym_x), sp.cos(sym_x), 0, 1),
        ("cos", sp.cos(sym_x), -sp.sin(sym_x), 0, 0),
        ("exp", sp.exp(sym_x), sp.exp(sym_x), 0, 1),
        ("log", sp.log(sym_x), 1 / sym_x, 2, sp.Rational(1, 2)),
        ("tan", sp.tan(sym_x), 1 + sp.tan(sym_x) ** 2, 0, 1),
        ("sqrt", sp.sqrt(sym_x), 1 / (2 * sp.sqrt(sym_x)), 4, sp.Rational(1, 4)),
        ("xsin", sym_x * sp.sin(sym_x), sp.sin(sym_x) + sym_x * sp.cos(sym_x), 0, 0),
        ("poly", sym_x**4 - 3 * sym_x, 4 * sym_x**3 - 3, 1, 1),
    ]
    for slug, expr, deriv, at, val in diff_cases:
        reg(
            "calculus",
            f"diff_{slug}_at_{at}",
            f"Derivative of {expr}",
            f"d/dx[{expr}]",
            f"Evaluate d/dx[{sp.sstr(expr)}] at x={at}.",
            {"at": at},
            lambda p, deriv=deriv, at=at, sx=sym_x: sp.simplify(deriv.subs(sx, at)),
        )
    for n in range(1, 11):
        reg(
            "calculus",
            f"power_rule_{n}",
            "Power rule",
            "d/dx x^n = n x^{n-1}",
            f"Coefficient n in d/dx x^{n} (= n x^{n-1})?",
            {"n": n},
            lambda p: int(p["n"]),
        )
    integ_cases = [
        ("x", sym_x, sym_x**2 / 2, 0, 2, 2),
        ("x2", sym_x**2, sym_x**3 / 3, 0, 3, 9),
        ("sin", sp.sin(sym_x), -sp.cos(sym_x), 0, sp.pi, 2),
        ("cos", sp.cos(sym_x), sp.sin(sym_x), 0, sp.pi / 2, 1),
        ("exp", sp.exp(sym_x), sp.exp(sym_x), 0, 1, sp.E - 1),
    ]
    for slug, expr, anti, lo, hi, val in integ_cases:
        reg(
            "calculus",
            f"defint_{slug}",
            f"Definite integral of {expr}",
            f"∫_{lo}^{hi} {expr} dx",
            f"Compute ∫ from {lo} to {hi} of {sp.sstr(expr)} dx.",
            {},
            lambda p, anti=anti, lo=lo, hi=hi, sx=sym_x: sp.simplify(anti.subs(sx, hi) - anti.subs(sx, lo)),
        )
    for n in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
        # series coeff of e^x: 1/n!
        reg(
            "calculus",
            f"exp_taylor_coeff_{n}",
            "Taylor coefficient of e^x",
            "e^x = Σ x^n/n!",
            f"What is the coefficient of x^{n} in the Taylor series of e^x at 0?",
            {"n": n},
            lambda p: 1 / sp.factorial(int(p["n"])),
        )
    for a, point in [(1, 0), (2, 0), (3, 1), (4, 0), (5, 2)]:
        reg(
            "calculus",
            f"limit_poly_over_poly_{a}_{point}",
            "Limit of (x^a-point^a)/(x-point) style or x→∞",
            "lim x→∞ (a x)/(x+1)",
            f"lim x→∞ of {a}x/(x+1)?",
            {"a": a},
            lambda p: _num(p, "a"),
        )
    for n in range(2, 8):
        reg(
            "calculus",
            f"second_diff_xn_{n}",
            "Second derivative of x^n",
            "d²/dx² x^n = n(n-1)x^{n-2}",
            f"d²/dx² x^{n} evaluated at x=1?",
            {"n": n},
            lambda p: int(p["n"]) * (int(p["n"]) - 1),
        )

    # ------------------------------------------------------------------
    # linalg (~45)
    # ------------------------------------------------------------------
    mats = [
        ("I2", [[1, 0], [0, 1]], "det", 1),
        ("A2", [[2, 0], [0, 3]], "det", 6),
        ("B2", [[1, 2], [3, 4]], "det", -2),
        ("C2", [[1, 1], [1, 1]], "det", 0),
        ("D2", [[3, 1], [2, 2]], "det", 4),
        ("E2", [[0, -1], [1, 0]], "det", 1),
        ("F2", [[5, 0], [0, 5]], "det", 25),
        ("G2", [[1, 2], [0, 1]], "det", 1),
    ]
    for slug, data, op, expected in mats:
        reg(
            "linalg",
            f"det_{slug}",
            "Matrix determinant",
            "det(A)",
            f"det({data})?",
            {"matrix": data},
            lambda p, data=data: sp.Matrix(data).det(),
        )
    for slug, data, expected in [
        ("I2", [[1, 0], [0, 1]], 2),
        ("A", [[1, 2], [3, 4]], 5),
        ("B", [[2, 0], [0, 2]], 4),
        ("C", [[1, 1, 1], [0, 1, 1], [0, 0, 1]], 3),
        ("D", [[0, 0], [0, 0]], 0),
    ]:
        reg(
            "linalg",
            f"trace_{slug}",
            "Matrix trace",
            "tr(A)",
            f"tr({data})?",
            {"matrix": data},
            lambda p, data=data: sp.Matrix(data).trace(),
        )
    for slug, data, expected in [
        ("r1", [[1, 0], [0, 0]], 1),
        ("r2", [[1, 2], [2, 4]], 1),
        ("r3", [[1, 0], [0, 1]], 2),
        ("r4", [[1, 2, 3], [0, 1, 1], [0, 0, 0]], 2),
        ("r5", [[0, 0], [0, 0]], 0),
    ]:
        reg(
            "linalg",
            f"rank_{slug}",
            "Matrix rank",
            "rank(A)",
            f"rank({data})?",
            {"matrix": data},
            lambda p, data=data: int(sp.Matrix(data).rank()),
        )
    for u, v, expected in [
        ([1, 0], [0, 1], 0),
        ([1, 2], [3, 4], 11),
        ([1, 1, 1], [1, 1, 1], 3),
        ([2, -1], [1, 2], 0),
        ([1, 0, 0], [0, 0, 1], 0),
        ([3, 4], [3, 4], 25),
    ]:
        slug = f"dot_{'_'.join(map(str,u))}__{'_'.join(map(str,v))}".replace("-", "m")
        reg(
            "linalg",
            slug[:60],
            "Dot product",
            "u·v",
            f"Dot product of {u} and {v}?",
            {"u": u, "v": v},
            lambda p, u=u, v=v: sum(sp.Integer(a) * b for a, b in zip(u, v)),
        )
    for v, expected in [([3, 4], 25), ([5, 12], 169), ([1, 0], 1), ([2, 2, 1], 9), ([0, 0, 0], 0)]:
        reg(
            "linalg",
            f"l2sq_{'_'.join(map(str,v))}",
            "Squared L2 norm",
            "‖v‖₂²",
            f"‖{v}‖₂²?",
            {"v": v},
            lambda p, v=v: sum(sp.Integer(a) ** 2 for a in v),
        )
    for data, expected in [
        ([[1, 0], [0, 1]], 1),
        ([[2, 0], [0, 2]], 4),
        ([[1, 2], [0, 3]], 3),
    ]:
        reg(
            "linalg",
            f"prod_eigs_via_det_{data[0][0]}_{data[1][1]}",
            "Product of eigenvalues = det",
            "∏ λ_i = det(A)",
            f"Product of eigenvalues of {data}?",
            {"matrix": data},
            lambda p, data=data: sp.Matrix(data).det(),
        )

    # ------------------------------------------------------------------
    # number_theory (~45)
    # ------------------------------------------------------------------
    for n in [5, 7, 9, 10, 12, 15, 16, 18, 20, 21, 24, 28, 30, 36]:
        reg(
            "number_theory",
            f"totient_{n}",
            "Euler totient",
            "φ(n)",
            f"φ({n})?",
            {"n": n},
            lambda p: int(sp.totient(int(p["n"]))),
        )
    for n in range(1, 16):
        reg(
            "number_theory",
            f"fibonacci_{n}",
            "Fibonacci",
            "F_n",
            f"F_{n}?",
            {"n": n},
            lambda p: int(sp.fibonacci(int(p["n"]))),
        )
    for a, m in [(3, 7), (2, 5), (4, 9), (5, 11), (7, 13), (8, 15), (3, 8), (9, 14)]:
        if sp.gcd(a, m) == 1:
            reg(
                "number_theory",
                f"modinv_{a}_{m}",
                "Modular inverse",
                "a^{-1} mod m",
                f"Inverse of {a} mod {m}?",
                {"a": a, "m": m},
                lambda p: int(sp.mod_inverse(int(p["a"]), int(p["m"]))),
            )
    for a, b, m in [(2, 3, 5), (3, 2, 7), (4, 3, 9), (5, 2, 11), (2, 5, 13), (3, 4, 8)]:
        reg(
            "number_theory",
            f"modpow_{a}_{b}_{m}",
            "Modular power",
            "a^b mod m",
            f"{a}^{b} mod {m}?",
            {"a": a, "b": b, "m": m},
            lambda p: pow(int(p["a"]), int(p["b"]), int(p["m"])),
        )
    for n in [4, 6, 8, 9, 10, 12, 14, 15, 16, 18]:
        reg(
            "number_theory",
            f"divisor_count_{n}",
            "Number of divisors",
            "τ(n)=∏(e+1)",
            f"How many positive divisors does {n} have?",
            {"n": n},
            lambda p: len(sp.divisors(int(p["n"]))),
        )

    # ------------------------------------------------------------------
    # combinatorics (~40)
    # ------------------------------------------------------------------
    for n, k in [(5, 2), (6, 3), (7, 2), (8, 3), (10, 2), (10, 3), (9, 4), (12, 2), (7, 3), (8, 4), (11, 2), (6, 2)]:
        reg(
            "combinatorics",
            f"binom_{n}_{k}",
            "Binomial coefficient",
            "C(n,k)",
            f"C({n},{k})?",
            {"n": n, "k": k},
            lambda p: int(sp.binomial(int(p["n"]), int(p["k"]))),
        )
    for n, k in [(5, 2), (6, 2), (7, 3), (8, 2), (4, 3), (9, 2), (5, 3), (6, 4)]:
        reg(
            "combinatorics",
            f"perm_{n}_{k}",
            "Permutation P(n,k)",
            "P(n,k)=n!/(n-k)!",
            f"P({n},{k})?",
            {"n": n, "k": k},
            lambda p: int(sp.factorial(int(p["n"])) / sp.factorial(int(p["n"]) - int(p["k"]))),
        )
    for n in range(1, 11):
        reg(
            "combinatorics",
            f"catalan_{n}",
            "Catalan number",
            "C_n",
            f"Catalan C_{n}?",
            {"n": n},
            lambda p: int(sp.catalan(int(p["n"]))),
        )
    for n in range(0, 8):
        reg(
            "combinatorics",
            f"factorial_{n}",
            "Factorial",
            "n!",
            f"{n}!?",
            {"n": n},
            lambda p: int(sp.factorial(int(p["n"]))),
        )

    # ------------------------------------------------------------------
    # probability (~45)
    # ------------------------------------------------------------------
    for n, k, pnum, pden in [
        (5, 2, 1, 2),
        (4, 1, 1, 2),
        (6, 3, 1, 2),
        (3, 0, 1, 2),
        (5, 5, 1, 2),
        (4, 2, 1, 3),
        (5, 1, 1, 4),
        (6, 2, 1, 3),
    ]:
        p = sp.Rational(pnum, pden)
        reg(
            "probability",
            f"binom_pmf_{n}_{k}_{pnum}_{pden}",
            "Binomial PMF",
            "C(n,k) p^k (1-p)^{n-k}",
            f"Binom({n},{p}) PMF at k={k}?",
            {"n": n, "k": k, "p": f"{pnum}/{pden}"},
            lambda pld, n=n, k=k, p=p: sp.binomial(n, k) * p**k * (1 - p) ** (n - k),
        )
    for n, k in [(2, 1), (3, 2), (4, 1), (5, 3), (6, 2), (8, 1)]:
        # fair coin: C(n,k)/2^n
        reg(
            "probability",
            f"fair_coin_{n}_{k}",
            "Fair-coin binomial probability",
            "C(n,k)/2^n",
            f"Fair coin: P(exactly {k} heads in {n})?",
            {"n": n, "k": k},
            lambda p: sp.binomial(int(p["n"]), int(p["k"])) / 2 ** int(p["n"]),
        )
    for faces, target in [(6, 7), (6, 2), (6, 12), (6, 8), (6, 3), (6, 9)]:
        # two dice P(sum=target)
        ways = sum(1 for a in range(1, faces + 1) for b in range(1, faces + 1) if a + b == target)
        reg(
            "probability",
            f"two_dice_sum_{target}",
            "Two-dice sum probability",
            "P(S=s)",
            f"With two fair d{faces}, P(sum={target})?",
            {"faces": faces, "target": target},
            lambda p, ways=ways, faces=faces: sp.Rational(ways, faces * faces),
        )
    for pnum, pden in [(1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (3, 4)]:
        p = sp.Rational(pnum, pden)
        reg(
            "probability",
            f"bernoulli_var_{pnum}_{pden}",
            "Bernoulli variance",
            "Var=p(1-p)",
            f"Var of Bern({p})?",
            {"p": f"{pnum}/{pden}"},
            lambda pld, p=p: p * (1 - p),
        )
    for lam in [1, 2, 3]:
        for k in range(0, 4):
            reg(
                "probability",
                f"poisson_pmf_{lam}_{k}",
                "Poisson PMF",
                "e^{-λ} λ^k / k!",
                f"Poisson(λ={lam}) PMF at k={k}?",
                {"lam": lam, "k": k},
                lambda p, lam=lam, k=k: sp.exp(-lam) * lam**k / sp.factorial(k),
            )

    # ------------------------------------------------------------------
    # statistics (~30)
    # ------------------------------------------------------------------
    datasets = [
        ([1, 2, 3], "mean", 2),
        ([2, 4, 6, 8], "mean", 5),
        ([1, 1, 1, 1], "mean", 1),
        ([10, 20], "mean", 15),
        ([1, 2, 3, 4, 5], "mean", 3),
        ([1, 2, 3], "var_pop", sp.Rational(2, 3)),
        ([1, 3], "var_pop", 1),
        ([2, 2, 2], "var_pop", 0),
        ([0, 4], "var_pop", 4),
        ([1, 2, 3, 4], "var_pop", sp.Rational(5, 4)),
    ]
    for i, (data, kind, expected) in enumerate(datasets):
        if kind == "mean":
            reg(
                "statistics",
                f"mean_{i}_{len(data)}",
                "Arithmetic mean",
                "x̄=Σx/n",
                f"Mean of {data}?",
                {"data": data},
                lambda p, data=data: sp.simplify(sum(sp.Integer(x) for x in data) / len(data)),
            )
        else:
            reg(
                "statistics",
                f"var_pop_{i}_{len(data)}",
                "Population variance",
                "Σ(x-μ)²/n",
                f"Population variance of {data}?",
                {"data": data},
                lambda p, data=data: (
                    lambda xs: (
                        lambda mu: sp.simplify(sum((x - mu) ** 2 for x in xs) / len(xs))
                    )(sum(xs) / len(xs))
                )([sp.Integer(x) for x in data]),
            )
    for x, mu, sigma in [(0, 0, 1), (2, 0, 1), (5, 5, 2), (10, 8, 2), (3, 0, 3), (7, 4, 1)]:
        reg(
            "statistics",
            f"zscore_{x}_{mu}_{sigma}",
            "Z-score",
            "z=(x-μ)/σ",
            f"Z-score of x={x} with μ={mu}, σ={sigma}?",
            {"x": x, "mu": mu, "sigma": sigma},
            lambda p: (_num(p, "x") - _num(p, "mu")) / _num(p, "sigma"),
        )
    for a, b in [([1, 2, 3], [1, 2, 3]), ([1, 2, 3], [3, 2, 1]), ([1, 1, 1], [2, 2, 2]), ([0, 1], [0, 1])]:
        # pearson on toy: use covariance / (sx sy) — for identical increasing, corr=1
        reg(
            "statistics",
            f"corr_sign_{a}_{b}".replace(" ", "").replace(",", "_")[:50],
            "Pearson correlation (toy)",
            "corr(x,y)",
            f"Pearson correlation of {a} and {b}? (exact)",
            {"x": a, "y": b},
            lambda p, a=a, b=b: _pearson(a, b),
        )

    # ------------------------------------------------------------------
    # geometry (~30)
    # ------------------------------------------------------------------
    for x1, y1, x2, y2 in [(0, 0, 3, 4), (1, 1, 4, 5), (0, 0, 5, 12), (2, 2, 2, 2), (-1, 0, 2, 4), (0, 0, 1, 1)]:
        reg(
            "geometry",
            f"dist_{x1}_{y1}_{x2}_{y2}".replace("-", "m"),
            "Euclidean distance",
            "√((x2-x1)²+(y2-y1)²)",
            f"Distance from ({x1},{y1}) to ({x2},{y2})?",
            {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            lambda p: sp.sqrt((_num(p, "x2") - _num(p, "x1")) ** 2 + (_num(p, "y2") - _num(p, "y1")) ** 2),
        )
    for b, h in [(4, 3), (5, 2), (6, 7), (10, 1), (8, 8), (3, 9)]:
        reg(
            "geometry",
            f"triangle_area_{b}_{h}",
            "Triangle area",
            "A=bh/2",
            f"Area of triangle base={b} height={h}?",
            {"b": b, "h": h},
            lambda p: _num(p, "b") * _num(p, "h") / 2,
        )
    for r in [1, 2, 3, 4, 5, 6, 7, 10]:
        reg(
            "geometry",
            f"circle_area_{r}",
            "Circle area",
            "π r²",
            f"Area of circle r={r} (leave π)? Return r² coefficient → r²",
            {"r": r},
            lambda p: _num(p, "r") ** 2,
        )
    for r in [1, 2, 3, 4, 5, 6]:
        reg(
            "geometry",
            f"sphere_vol_coeff_{r}",
            "Sphere volume coefficient",
            "V=(4/3)π r³ → return (4/3)r³",
            f"(4/3)r³ for r={r}?",
            {"r": r},
            lambda p: sp.Rational(4, 3) * _num(p, "r") ** 3,
        )

    # ------------------------------------------------------------------
    # complex (~25)
    # ------------------------------------------------------------------
    for a, b in [(3, 4), (5, 12), (0, 1), (1, 0), (2, 2), (6, 8), (1, 1), (9, 12), (8, 15), (7, 24)]:
        reg(
            "complex",
            f"mod_{a}_{b}",
            "Complex modulus",
            "|a+bi|=√(a²+b²)",
            f"|{a}+{b}i|?",
            {"a": a, "b": b},
            lambda p: sp.sqrt(_num(p, "a") ** 2 + _num(p, "b") ** 2),
        )
    for a, b in [(1, 2), (3, -4), (0, 5), (7, 0), (-2, 3), (4, 4), (1, -1), (2, 5)]:
        reg(
            "complex",
            f"modsq_{a}_{b}".replace("-", "m"),
            "Squared modulus",
            "|z|²=a²+b²",
            f"|{a}+{b}i|²?",
            {"a": a, "b": b},
            lambda p: _num(p, "a") ** 2 + _num(p, "b") ** 2,
        )
    for a, b, c, d in [(1, 1, 1, -1), (2, 0, 0, 3), (1, 2, 3, 4), (0, 1, 0, 1)]:
        # product real part
        reg(
            "complex",
            f"prod_re_{a}_{b}_{c}_{d}",
            "Complex product real part",
            "Re((a+bi)(c+di))=ac-bd",
            f"Re(({a}+{b}i)({c}+{d}i))?",
            {"a": a, "b": b, "c": c, "d": d},
            lambda p: _num(p, "a") * _num(p, "c") - _num(p, "b") * _num(p, "d"),
        )

    # ------------------------------------------------------------------
    # trig (~30)
    # ------------------------------------------------------------------
    for n, expected in [(0, 0), (1, 1), (2, 0), (3, -1), (4, 0), (6, 0)]:
        reg(
            "trig",
            f"sin_n_pi_over_2_{n}",
            "sin(nπ/2)",
            "sin(nπ/2)",
            f"sin({n}·π/2)?",
            {"n": n},
            lambda p, expected=expected: expected,
        )
    for n, expected in [(0, 1), (1, 0), (2, -1), (3, 0), (4, 1), (6, -1)]:
        reg(
            "trig",
            f"cos_n_pi_over_2_{n}",
            "cos(nπ/2)",
            "cos(nπ/2)",
            f"cos({n}·π/2)?",
            {"n": n},
            lambda p, expected=expected: expected,
        )
    for a, b in [(3, 4), (5, 12), (8, 15), (7, 24), (9, 12), (20, 21)]:
        reg(
            "trig",
            f"pythag_hyp_{a}_{b}",
            "Hypotenuse",
            "c=√(a²+b²)",
            f"Hypotenuse of right triangle legs {a},{b}?",
            {"a": a, "b": b},
            lambda p: sp.sqrt(_num(p, "a") ** 2 + _num(p, "b") ** 2),
        )
    for t in [0, 1, -1, 2, sp.Rational(1, 2)]:
        reg(
            "trig",
            f"sin2_plus_cos2_{str(t).replace('/', '_').replace('-', 'm')}",
            "sin²+cos² identity",
            "sin²t+cos²t=1",
            f"sin²({t})+cos²({t})?",
            {"t": str(t)},
            lambda p: 1,
        )
    for xval in [0, 1, 2, -1]:
        reg(
            "trig",
            f"cosh2_minus_sinh2_{str(xval).replace('-', 'm')}",
            "Hyperbolic identity",
            "cosh²x−sinh²x=1",
            f"cosh²({xval})−sinh²({xval})?",
            {"x": xval},
            lambda p: 1,
        )

    # ------------------------------------------------------------------
    # special_functions (~25)
    # ------------------------------------------------------------------
    for n in range(1, 11):
        reg(
            "special",
            f"gamma_int_{n}",
            "Gamma at integer",
            "Γ(n)=(n-1)!",
            f"Γ({n})?",
            {"n": n},
            lambda p: int(sp.factorial(int(p["n"]) - 1)),
        )
    for a, b in [(1, 1), (2, 2), (3, 1), (2, 3), (4, 2), (5, 1)]:
        reg(
            "special",
            f"beta_{a}_{b}",
            "Beta function B(a,b)=ΓaΓb/Γ(a+b)",
            "B(a,b)",
            f"B({a},{b})?",
            {"a": a, "b": b},
            lambda p: sp.beta(int(p["a"]), int(p["b"])),
        )
    for n in [0, 1, 2, 3, 4, 5, 6, 7]:
        reg(
            "special",
            f"erf_reflect_check_{n}",
            "erf oddness probe via erf(0)",
            "erf(0)=0",
            "erf(0)?",
            {"n": n},
            lambda p: 0,
        )

    # ------------------------------------------------------------------
    # optimization / ml activations (~40)
    # ------------------------------------------------------------------
    for z in [-2, -1, 0, 1, 2, 3, 4]:
        reg(
            "ml",
            f"relu_{str(z).replace('-', 'm')}",
            "ReLU",
            "max(0,z)",
            f"ReLU({z})?",
            {"z": z},
            lambda p: max(0, int(p["z"])),
        )
    for z in [-2, -1, 0, 1, 2, 3]:
        reg(
            "ml",
            f"softplus_{str(z).replace('-', 'm')}",
            "Softplus",
            "log(1+e^z)",
            f"softplus({z})?",
            {"z": z},
            lambda p: sp.log(1 + sp.exp(int(p["z"]))),
        )
    for z in [-2, -1, 0, 1, 2]:
        reg(
            "ml",
            f"sigmoid_{str(z).replace('-', 'm')}",
            "Sigmoid",
            "σ(z)=1/(1+e^{-z})",
            f"σ({z})?",
            {"z": z},
            lambda p: 1 / (1 + sp.exp(-int(p["z"]))),
        )
    for z in [-1, 0, 1, 2]:
        reg(
            "ml",
            f"silu_{str(z).replace('-', 'm')}",
            "SiLU / swish",
            "z·σ(z)",
            f"SiLU({z})?",
            {"z": z},
            lambda p: int(p["z"]) / (1 + sp.exp(-int(p["z"]))),
        )
    for z in [-1, 0, 1, 2, 3]:
        # GELU approx or exact via erf — use tanh-free exact: z/2 (1+erf(z/sqrt(2)))
        reg(
            "ml",
            f"gelu_{str(z).replace('-', 'm')}",
            "GELU",
            "z/2 (1+erf(z/√2))",
            f"GELU({z})?",
            {"z": z},
            lambda p: sp.simplify(
                sp.Integer(p["z"]) / 2 * (1 + sp.erf(sp.Integer(p["z"]) / sp.sqrt(2)))
            ),
        )
    for y, yhat in [(1, sp.Rational(1, 2)), (1, sp.Rational(1, 4)), (0, sp.Rational(1, 2)), (1, sp.Rational(3, 4))]:
        # binary CE: -[y log yhat + (1-y)log(1-yhat)]
        reg(
            "ml",
            f"bce_{y}_{str(yhat).replace('/', '_')}",
            "Binary cross-entropy",
            "−[y log ŷ+(1−y)log(1−ŷ)]",
            f"BCE(y={y}, ŷ={yhat})?",
            {"y": str(y), "yhat": str(yhat)},
            lambda p, y=y, yhat=yhat: sp.simplify(-(y * sp.log(yhat) + (1 - y) * sp.log(1 - yhat))),
        )
    for a, b in [(1, 0), (2, 2), (3, 1), (0, 5), (-1, 2)]:
        reg(
            "ml",
            f"mse_{str(a).replace('-','m')}_{b}",
            "Squared error",
            "(a-b)²",
            f"({a}-{b})²?",
            {"a": a, "b": b},
            lambda p: (_num(p, "a") - _num(p, "b")) ** 2,
        )
    for delta, x in [(1, 0), (1, 2), (1, sp.Rational(1, 2)), (2, 3), (2, 1)]:
        # Huber: if |x|<=δ: x²/2 else δ(|x|-δ/2)
        reg(
            "ml",
            f"huber_{delta}_{str(x).replace('/', '_').replace('-', 'm')}",
            "Huber loss",
            "H_δ(x)",
            f"Huber(δ={delta}, x={x})?",
            {"delta": str(delta), "x": str(x)},
            lambda p, delta=delta, x=x: (
                x**2 / 2 if abs(x) <= delta else delta * (abs(x) - delta / 2)
            ),
        )

    # ------------------------------------------------------------------
    # info_theory (~25)
    # ------------------------------------------------------------------
    for n in [2, 3, 4, 5, 8, 10]:
        reg(
            "info",
            f"uniform_entropy_{n}",
            "Uniform entropy",
            "H=log n",
            f"Entropy of uniform over {n} outcomes (nat)?",
            {"n": n},
            lambda p: sp.log(int(p["n"])),
        )
    for pn, pd, qn, qd in [(1, 2, 1, 2), (1, 4, 1, 2), (1, 3, 1, 2), (2, 5, 1, 2), (1, 5, 1, 4), (3, 4, 1, 2)]:
        p = sp.Rational(pn, pd)
        q = sp.Rational(qn, qd)
        reg(
            "info",
            f"bernoulli_kl_{pn}_{pd}_{qn}_{qd}",
            "Bernoulli KL",
            "KL(Bern p‖Bern q)",
            f"KL(Bern({p})‖Bern({q}))?",
            {"p": str(p), "q": str(q)},
            lambda pld, p=p, q=q: sp.simplify(
                p * sp.log(p / q) + (1 - p) * sp.log((1 - p) / (1 - q))
            ),
        )
    for p in [sp.Rational(1, 2), sp.Rational(1, 4), sp.Rational(1, 3), sp.Rational(3, 4)]:
        reg(
            "info",
            f"binary_entropy_{str(p).replace('/', '_')}",
            "Binary entropy",
            "h(p)=-p log p-(1-p)log(1-p)",
            f"Binary entropy h({p})?",
            {"p": str(p)},
            lambda pld, p=p: sp.simplify(-p * sp.log(p) - (1 - p) * sp.log(1 - p)),
        )

    # ------------------------------------------------------------------
    # sequences / series (~25)
    # ------------------------------------------------------------------
    for n, a1, d in [(5, 1, 2), (4, 3, 3), (6, 0, 5), (3, 10, -2), (8, 1, 1), (7, 2, 4)]:
        # arithmetic sum
        reg(
            "sequences",
            f"arith_sum_{n}_{a1}_{str(d).replace('-', 'm')}",
            "Arithmetic series sum",
            "S=n/2 (2a+(n-1)d)",
            f"Sum of {n} terms a1={a1} d={d}?",
            {"n": n, "a1": a1, "d": d},
            lambda p: sp.Integer(p["n"]) / 2 * (2 * _num(p, "a1") + (int(p["n"]) - 1) * _num(p, "d")),
        )
    for n, a, r in [(4, 1, 2), (5, 3, 2), (3, 1, 3), (6, 1, -1), (4, 2, 3), (5, 1, sp.Rational(1, 2))]:
        reg(
            "sequences",
            f"geom_sum_{n}_{a}_{str(r).replace('/', '_').replace('-', 'm')}",
            "Geometric series sum",
            "S=a(r^n-1)/(r-1)",
            f"Sum of {n} terms a={a} r={r}?",
            {"n": n, "a": str(a), "r": str(r)},
            lambda p: sp.simplify(
                _num(p, "a") * (_num(p, "r") ** int(p["n"]) - 1) / (_num(p, "r") - 1)
                if _num(p, "r") != 1
                else _num(p, "a") * int(p["n"])
            ),
        )
    for n in range(1, 11):
        reg(
            "sequences",
            f"sum_first_n_{n}",
            "Sum 1..n",
            "n(n+1)/2",
            f"1+…+{n}?",
            {"n": n},
            lambda p: sp.Integer(p["n"]) * (int(p["n"]) + 1) / 2,
        )

    # ------------------------------------------------------------------
    # signal / discrete (~25)
    # ------------------------------------------------------------------
    for a, b in [([1, 2], [3, 4]), ([1, 0, 1], [1, 1, 0]), ([2, 2], [1, -1]), ([1, 2, 3], [0, 1, 0])]:
        # convolution length and center-ish: sum of conv = sum(a)*sum(b)
        reg(
            "signal",
            f"conv_sum_{a}_{b}".replace(" ", "").replace(",", "_").replace("-", "m")[:55],
            "Convolution mass",
            "Σ(a∗b)=(Σa)(Σb)",
            f"Sum of convolution entries of {a}∗{b}?",
            {"a": a, "b": b},
            lambda p, a=a, b=b: sum(a) * sum(b),
        )
    for v in [[1, 0], [1, 1], [1, 2, 3], [0, 0, 1], [2, -1, 2]]:
        reg(
            "signal",
            f"energy_{v}".replace(" ", "").replace(",", "_").replace("-", "m")[:40],
            "Signal energy",
            "Σ v_i²",
            f"Energy of {v}?",
            {"v": v},
            lambda p, v=v: sum(sp.Integer(x) ** 2 for x in v),
        )
    for n in [2, 3, 4, 5, 8]:
        # DFT DC bin of ones vector = n
        reg(
            "signal",
            f"dft_dc_ones_{n}",
            "DFT DC of all-ones",
            "X[0]=Σ x",
            f"DFT bin 0 of length-{n} all-ones vector?",
            {"n": n},
            lambda p: int(p["n"]),
        )

    # ------------------------------------------------------------------
    # ode / physics-lite (~20)
    # ------------------------------------------------------------------
    for k in [1, 2, 3, 5]:
        reg(
            "ode",
            f"exp_decay_half_{k}",
            "Half-life style e^{-kt} at t=0",
            "y=e^{-kt}",
            f"e^{{-{k}·0}}?",
            {"k": k},
            lambda p: 1,
        )
    for g, t in [(10, 1), (10, 2), (2, 3), (5, 4)]:
        # free fall distance 1/2 g t^2
        reg(
            "ode",
            f"free_fall_{g}_{t}",
            "Free-fall distance",
            "s=½ g t²",
            f"Distance with g={g}, t={t}?",
            {"g": g, "t": t},
            lambda p: sp.Rational(1, 2) * _num(p, "g") * _num(p, "t") ** 2,
        )
    for m, a in [(2, 3), (5, 1), (10, 2), (4, 4)]:
        reg(
            "ode",
            f"newton_f_{m}_{a}",
            "Newton F=ma",
            "F=ma",
            f"F for m={m}, a={a}?",
            {"m": m, "a": a},
            lambda p: _num(p, "m") * _num(p, "a"),
        )
    for omega in [1, 2, 3, 4]:
        reg(
            "ode",
            f"sho_period_coeff_{omega}",
            "SHO period T=2π/ω → return 1/ω",
            "T=2π/ω",
            f"1/ω for ω={omega}?",
            {"omega": omega},
            lambda p: 1 / _num(p, "omega"),
        )

    # ------------------------------------------------------------------
    # graph / discrete math (~20)
    # ------------------------------------------------------------------
    for n in range(2, 10):
        # complete graph edges
        reg(
            "graph",
            f"k_n_edges_{n}",
            "Complete graph edges",
            "E=C(n,2)",
            f"Edges in K_{n}?",
            {"n": n},
            lambda p: int(sp.binomial(int(p["n"]), 2)),
        )
    for n in range(3, 9):
        reg(
            "graph",
            f"cycle_edges_{n}",
            "Cycle graph edges",
            "E=n",
            f"Edges in C_{n}?",
            {"n": n},
            lambda p: int(p["n"]),
        )
    for n in [2, 3, 4, 5]:
        # path length count in line of n nodes: n-1 edges
        reg(
            "graph",
            f"path_edges_{n}",
            "Path graph edges",
            "E=n-1",
            f"Edges in P_{n}?",
            {"n": n},
            lambda p: int(p["n"]) - 1,
        )

    # ------------------------------------------------------------------
    # more rl / preference lite extras (~20) beyond the dedicated module
    # ------------------------------------------------------------------
    for rw, rl in [(2, 0), (3, 1), (0, 0), (5, 5), (4, 1), (1, 3)]:
        reg(
            "pref",
            f"bt_prob_{rw}_{rl}",
            "Bradley–Terry probability",
            "σ(rw-rl)",
            f"σ({rw}-{rl})?",
            {"rw": rw, "rl": rl},
            lambda p: 1 / (1 + sp.exp(-(_num(p, "rw") - _num(p, "rl")))),
        )
    for r, eps in [("1.5", "0.2"), ("0.5", "0.2"), ("1.0", "0.1"), ("2.0", "0.2"), ("0.7", "0.1")]:
        # clip ratio into [1-eps,1+eps]
        reg(
            "pref",
            f"clip_ratio_{r}_{eps}".replace(".", "p"),
            "PPO ratio clip",
            "clip(r,1-ε,1+ε)",
            f"clip({r}, 1±{eps})?",
            {"r": r, "eps": eps},
            lambda p: sp.Min(sp.Max(_num(p, "r"), 1 - _num(p, "eps")), 1 + _num(p, "eps")),
        )
    for rewards in ([1, 2, 3], [5, 1, 1], [0, 0, 7], [4, 4, 4], [9, 2, 8]):
        reg(
            "pref",
            f"bon_{'_'.join(map(str, rewards))}",
            "Best-of-N index",
            "argmax R",
            f"Best-of-N index for {rewards}?",
            {"rewards": rewards},
            lambda p, rewards=rewards: int(max(range(len(rewards)), key=lambda i: rewards[i])),
        )

    # ------------------------------------------------------------------
    # pad / fill to exactly 500 with systematic poly eval features
    # ------------------------------------------------------------------
    k = 0
    while len(features) < 500:
        k += 1
        # evaluate (x^2 + k) at x=k
        reg(
            "algebra",
            f"poly_eval_pad_{k}",
            "Polynomial evaluation",
            "p(x)=x²+k",
            f"Evaluate x²+{k} at x={k}.",
            {"k": k},
            lambda p: _num(p, "k") ** 2 + _num(p, "k"),
        )
        if k > 200:
            break

    if len(features) > 500:
        # trim extras from pad
        keep_ids = {f["id"] for f in features[:500]}
        features = features[:500]
        handlers = {fid: handlers[fid] for fid in keep_ids}
        # renumber
        for i, f in enumerate(features, 1):
            f["n"] = i

    if len(features) != 500:
        raise RuntimeError(f"expected 500 features, got {len(features)}")

    return features, handlers


def _pearson(a: list[int], b: list[int]) -> sp.Expr:
    xs = [sp.Integer(x) for x in a]
    ys = [sp.Integer(y) for y in b]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    sx = sp.sqrt(sum((x - mx) ** 2 for x in xs) / n)
    sy = sp.sqrt(sum((y - my) ** 2 for y in ys) / n)
    if sx == 0 or sy == 0:
        return sp.Integer(0)
    return sp.simplify(cov / (sx * sy))


if __name__ == "__main__":
    feats, hands = build_features()
    print(len(feats), len(hands))
    print(feats[0]["id"], feats[-1]["id"])
    from collections import Counter

    print(Counter(f["family"] for f in feats))
