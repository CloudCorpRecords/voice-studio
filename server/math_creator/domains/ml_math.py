from __future__ import annotations

import sympy as sp

from server.math_creator.common import nz, pack_number, pack_text
from server.math_creator.types import Generator, Step


def sample_dot(rng, difficulty: int) -> dict:
    length = 2 if difficulty < 3 else 3 if difficulty < 5 else 4
    limit = 2 + difficulty
    return {
        "u": [rng.randint(-limit, limit) for _ in range(length)],
        "v": [nz(rng, difficulty, limit=limit) for _ in range(length)],
    }


def solve_dot(params: dict):
    u = [sp.Integer(x) for x in params["u"]]
    v = [sp.Integer(x) for x in params["v"]]
    value = sum(a * b for a, b in zip(u, v))
    steps = [
        Step("Pairs", sp.latex(value), "Multiply matching coordinates and add."),
    ]
    return pack_number(
        value,
        prompt=f"Compute the dot product of {params['u']} and {params['v']}.",
        latex=sp.latex(sp.Matrix(u).dot(sp.Matrix(v))),
        steps=steps,
    )


def sample_l2(rng, difficulty: int) -> dict:
    length = 2 if difficulty < 4 else 3
    limit = 2 + difficulty // 2
    return {"v": [nz(rng, difficulty, limit=limit) for _ in range(length)]}


def solve_l2(params: dict):
    coords = [sp.Integer(x) for x in params["v"]]
    value = sum(c**2 for c in coords)
    steps = [Step("Sum of squares", sp.latex(value), "The squared L2 norm adds the squares of the coordinates.")]
    return pack_number(
        value,
        prompt=f"Compute the squared L2 norm of {params['v']}.",
        latex=sp.latex(value),
        steps=steps,
    )


def sample_softmax(rng, difficulty: int) -> dict:
    length = 2 if difficulty < 3 else 3
    return {"z": [rng.randint(-2, 1 + difficulty // 2) for _ in range(length)]}


def solve_softmax(params: dict):
    logits = [sp.Integer(z) for z in params["z"]]
    weights = [sp.exp(z) for z in logits]
    denom = sum(weights)
    probs = sp.Matrix([sp.simplify(w / denom) for w in weights])
    steps = [
        Step("Exponentials", sp.latex(sp.Matrix(weights)), "Exponentiate each logit."),
        Step("Normalize", sp.latex(probs), "Divide by the sum so the coordinates add to 1."),
    ]
    return pack_text(
        prompt=f"Compute the softmax of the logits {params['z']}.",
        latex=sp.latex(probs),
        answer=sp.sstr(probs),
        answer_latex=sp.latex(probs),
        steps=steps,
        value=None,
    )


def sample_sigmoid(rng, difficulty: int) -> dict:
    return {"x": rng.randint(-min(4, difficulty + 1), min(4, difficulty + 1))}


def solve_sigmoid(params: dict):
    x = sp.Integer(params["x"])
    sigma = sp.simplify(1 / (1 + sp.exp(-x)))
    deriv = sp.simplify(sigma * (1 - sigma))
    steps = [
        Step("Sigmoid", sp.latex(sigma), "σ(x) = 1 / (1 + e to the -x)."),
        Step("Derivative", sp.latex(deriv), "The derivative is σ(x) times (1 − σ(x))."),
    ]
    return pack_number(
        deriv,
        prompt=f"Compute the derivative of the logistic sigmoid at x = {x}.",
        latex=sp.latex(deriv),
        steps=steps,
    )


def sample_cross_entropy(rng, difficulty: int) -> dict:
    del difficulty
    denom = rng.choice([2, 4, 5, 8, 10])
    numer = rng.randint(1, denom - 1)
    index = rng.choice([0, 1])
    return {"numer": numer, "denom": denom, "index": index}


def solve_cross_entropy(params: dict):
    q = sp.Rational(int(params["numer"]), int(params["denom"]))
    index = int(params["index"])
    prob = q if index == 0 else 1 - q
    if prob <= 0 or prob >= 1:
        raise ValueError("degenerate probability")
    loss = sp.simplify(-sp.log(prob))
    steps = [
        Step("Predicted probability of the true class", sp.latex(prob), "Read the coordinate of the one-hot label."),
        Step("Cross-entropy", sp.latex(loss), "The loss is the negative log of that probability."),
    ]
    other = sp.simplify(1 - prob)
    shown = (prob, other) if index == 0 else (other, prob)
    return pack_number(
        loss,
        prompt=(
            f"The true class is index {index} in a 2-class problem, and the predicted distribution is "
            f"({shown[0]}, {shown[1]}). Compute the cross-entropy."
        ),
        latex=sp.latex(loss),
        steps=steps,
    )


def sample_kl(rng, difficulty: int) -> dict:
    del difficulty
    pd = rng.choice([2, 4, 5, 8])
    pn = rng.randint(1, pd - 1)
    qd = rng.choice([2, 4, 5, 8])
    qn = rng.randint(1, qd - 1)
    return {"pn": pn, "pd": pd, "qn": qn, "qd": qd}


def solve_kl(params: dict):
    p = sp.Rational(int(params["pn"]), int(params["pd"]))
    q = sp.Rational(int(params["qn"]), int(params["qd"]))
    p2 = 1 - p
    q2 = 1 - q
    if q == 0 or q2 == 0 or p == 0 or p2 == 0:
        raise ValueError("kl support")
    value = sp.simplify(p * sp.log(p / q) + p2 * sp.log(p2 / q2))
    steps = [
        Step("Distributions", rf"p=({sp.latex(p)}, {sp.latex(p2)}),\ q=({sp.latex(q)}, {sp.latex(q2)})", "Both distributions have full support."),
        Step("KL divergence", sp.latex(value), "Sum p log(p/q) over the two classes. The log is natural."),
    ]
    return pack_number(
        value,
        prompt=(
            f"Compute the KL divergence of p = ({p}, {p2}) from q = ({q}, {q2}), "
            "that is KL(p || q), using the natural logarithm."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


GENERATORS = [
    Generator("ml_math", "dot", "Dot product", "Exact integer dot product.", sample_dot, solve_dot),
    Generator("ml_math", "l2_squared", "Squared L2 norm", "Sum of squares, the quantity inside an L2 penalty.", sample_l2, solve_l2),
    Generator("ml_math", "softmax", "Softmax", "Exact softmax of a short logit vector.", sample_softmax, solve_softmax),
    Generator("ml_math", "sigmoid_derivative", "Sigmoid derivative", "σ(x)(1 − σ(x)) at an integer.", sample_sigmoid, solve_sigmoid),
    Generator("ml_math", "cross_entropy", "Cross-entropy", "Negative log probability of a one-hot label.", sample_cross_entropy, solve_cross_entropy),
    Generator("ml_math", "kl", "KL divergence", "KL(p || q) for two Bernoulli distributions.", sample_kl, solve_kl),
]
