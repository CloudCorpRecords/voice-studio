from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number, pos
from server.math_creator.types import Generator, Step


def sample_binomial(rng, difficulty: int) -> dict:
    n = rng.randint(2, 4 + difficulty)
    k = rng.randint(0, n)
    return {"n": n, "k": k}


def solve_binomial(params: dict):
    n = int(params["n"])
    k = int(params["k"])
    ways = sp.binomial(n, k)
    value = sp.Rational(ways, 2**n)
    steps = [
        Step("Outcomes", sp.latex(sp.Integer(2**n)), f"A fair coin tossed {n} times has {2**n} equally likely outcomes."),
        Step("Favorable", sp.latex(ways), f"The number of sequences with exactly {k} heads is C({n},{k})."),
        Step("Probability", sp.latex(value), "Divide the counts."),
    ]
    return pack_number(
        value,
        prompt=f"A fair coin is tossed {n} times. What is the probability of exactly {k} heads?",
        latex=rf"\binom{{{n}}}{{{k}}} / 2^{{{n}}}",
        steps=steps,
    )


_DICE = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]


def sample_dice(rng, difficulty: int) -> dict:
    del difficulty
    return {"total": rng.randint(2, 12)}


def solve_dice(params: dict):
    total = int(params["total"])
    ways = _DICE[total - 2]
    value = sp.Rational(ways, 36)
    steps = [
        Step("Sample space", "36", "Two fair dice have 36 equally likely outcomes."),
        Step("Favorable sums", str(ways), f"{ways} outcomes add to {total}."),
        Step("Probability", sp.latex(value), "Divide by 36 and simplify."),
    ]
    return pack_number(
        value,
        prompt=f"Two fair six-sided dice are rolled. What is the probability that the faces sum to {total}?",
        latex=rf"\frac{{{ways}}}{{36}}",
        steps=steps,
    )


def sample_bayes(rng, difficulty: int) -> dict:
    del difficulty
    prev_d = rng.choice([8, 10, 20, 25])
    prev_n = rng.randint(1, max(1, prev_d // 4))
    sens = rng.choice([(9, 10), (4, 5), (17, 20), (7, 10)])
    fpr = rng.choice([(1, 10), (1, 20), (1, 8), (3, 20)])
    return {
        "prev_n": prev_n,
        "prev_d": prev_d,
        "sens_n": sens[0],
        "sens_d": sens[1],
        "fpr_n": fpr[0],
        "fpr_d": fpr[1],
    }


def solve_bayes(params: dict):
    prev = sp.Rational(params["prev_n"], params["prev_d"])
    sens = sp.Rational(params["sens_n"], params["sens_d"])
    fpr = sp.Rational(params["fpr_n"], params["fpr_d"])
    numer = sp.simplify(sens * prev)
    denom = sp.simplify(numer + fpr * (1 - prev))
    value = sp.simplify(numer / denom)
    steps = [
        Step("Prior and rates", sp.latex(prev), "Use prevalence, sensitivity, and false-positive rate."),
        Step("Unnormalized true positives", sp.latex(numer), "Sensitivity times prevalence."),
        Step(
            "Bayes",
            sp.latex(value),
            "Divide by sensitivity times prevalence plus the false-positive contribution.",
        ),
    ]
    return pack_number(
        value,
        prompt=(
            f"A condition has prevalence {prev}, a test has sensitivity {sens}, "
            f"and false-positive rate {fpr}. "
            "Find the probability the condition is present given a positive test."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


def sample_expectation(rng, difficulty: int) -> dict:
    count = 3 if difficulty < 4 else 4
    values = [rng.randint(-band_local(difficulty), band_local(difficulty)) for _ in range(count)]
    weights = [pos(rng, difficulty, lo=1, hi=4 + difficulty) for _ in range(count)]
    return {"values": values, "weights": weights}


def band_local(difficulty: int) -> int:
    return {1: 4, 2: 6, 3: 8, 4: 10, 5: 12}[difficulty]


def solve_expectation(params: dict):
    values = [sp.Integer(v) for v in params["values"]]
    weights = [sp.Integer(w) for w in params["weights"]]
    total = sum(weights)
    value = sp.simplify(sum(v * w for v, w in zip(values, weights)) / total)
    rows = ", ".join(f"{v}\\ ({w})" for v, w in zip(values, weights))
    steps = [
        Step("Weights", sp.latex(total), "The probabilities are the weights divided by their sum."),
        Step("Weighted sum", sp.latex(value), "Multiply each value by its probability and add."),
    ]
    return pack_number(
        value,
        prompt=f"A discrete random variable takes values with weights {list(zip(params['values'], params['weights']))}. Find its expectation.",
        latex=rows,
        steps=steps,
    )


def sample_conditional(rng, difficulty: int) -> dict:
    del difficulty
    both = rng.randint(1, 4)
    a_only = rng.randint(1, 6)
    b_only = rng.randint(1, 6)
    neither = rng.randint(1, 8)
    return {"both": both, "a_only": a_only, "b_only": b_only, "neither": neither}


def solve_conditional(params: dict):
    both = int(params["both"])
    a_only = int(params["a_only"])
    b_only = int(params["b_only"])
    neither = int(params["neither"])
    total = both + a_only + b_only + neither
    a = both + a_only
    value = sp.Rational(both, a)
    steps = [
        Step("P(A)", sp.latex(sp.Rational(a, total)), f"|A| = {a} out of {total}."),
        Step("P(A ∩ B)", sp.latex(sp.Rational(both, total)), f"|A ∩ B| = {both}."),
        Step("Conditional", sp.latex(value), "P(B|A) = P(A ∩ B) / P(A)."),
    ]
    return pack_number(
        value,
        prompt=(
            f"In a sample of {total} outcomes, |A| = {a}, |B| = {both + b_only}, "
            f"and |A ∩ B| = {both}. Find P(B|A)."
        ),
        latex=rf"P(B\mid A)",
        steps=steps,
    )


GENERATORS = [
    Generator("probability", "binomial_fair", "Fair coin binomial", "Exact binomial probabilities at p = 1/2.", sample_binomial, solve_binomial),
    Generator("probability", "dice_sum", "Dice sum", "Probability a pair of dice shows a given sum.", sample_dice, solve_dice),
    Generator("probability", "bayes", "Bayes update", "Positive predictive value from prevalence and test rates.", sample_bayes, solve_bayes),
    Generator("probability", "expectation", "Expectation", "Exact expectation of a small discrete distribution.", sample_expectation, solve_expectation),
    Generator("probability", "conditional", "Conditional probability", "P(B|A) from a finite sample.", sample_conditional, solve_conditional),
]
