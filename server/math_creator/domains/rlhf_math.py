"""Problem generators for RLHF / preference-optimization math."""
from __future__ import annotations

import sympy as sp

from server.math_creator.common import pack_number
from server.math_creator.rlhf import (
    bradley_terry,
    bt_loss,
    dpo_loss,
    kl_penalty,
    policy_ratio,
    ppo_clip,
)
from server.math_creator.types import Generator, Step


def sample_bt_prob(rng, difficulty: int) -> dict:
    rw = rng.randint(0, 2 + difficulty)
    rl = rng.randint(0, 2 + difficulty)
    return {"r_w": rw, "r_l": rl}


def solve_bt_prob(params: dict):
    result = bradley_terry(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("Margin", sp.latex(sp.Integer(params["r_w"]) - sp.Integer(params["r_l"])), "Δ = r_w − r_l."),
        Step("Bradley–Terry", sp.latex(value), "P(win) = σ(Δ)."),
    ]
    return pack_number(
        value,
        prompt=f"Under Bradley–Terry, what is P(y_w ≻ y_l) when r_w={params['r_w']} and r_l={params['r_l']}?",
        latex=sp.latex(value),
        steps=steps,
    )


def sample_bt_loss(rng, difficulty: int) -> dict:
    # Keep margin small for readable exact answers.
    rw = rng.randint(1, 1 + difficulty // 2)
    rl = 0
    return {"r_w": rw, "r_l": rl}


def solve_bt_loss_gen(params: dict):
    result = bt_loss(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("BT probability", sp.latex(sp.sympify(result["prob"]["sstr"])), "σ(r_w − r_l)."),
        Step("Loss", sp.latex(value), "L = −log σ(r_w − r_l)."),
    ]
    return pack_number(
        value,
        prompt=f"Compute the Bradley–Terry pairwise loss for r_w={params['r_w']}, r_l={params['r_l']}.",
        latex=sp.latex(value),
        steps=steps,
    )


def sample_dpo(rng, difficulty: int) -> dict:
    del difficulty
    # Neutral or simple integer log-probs.
    choice = rng.choice(["neutral", "prefer_w"])
    if choice == "neutral":
        return {"log_pi_w": 0, "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1}
    return {"log_pi_w": 1, "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1}


def solve_dpo(params: dict):
    result = dpo_loss(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("DPO logits", sp.latex(sp.sympify(result["logits"]["sstr"])), "β times the implicit reward margin."),
        Step("Loss", sp.latex(value), "−log σ(logits)."),
    ]
    return pack_number(
        value,
        prompt=(
            f"Compute the DPO loss for log π_w={params['log_pi_w']}, log π_l={params['log_pi_l']}, "
            f"log π_ref_w={params['log_ref_w']}, log π_ref_l={params['log_ref_l']}, β={params['beta']}."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


def sample_ppo(rng, difficulty: int) -> dict:
    del difficulty
    # Inside-clip or boundary cases with exact rationals.
    cases = [
        {"ratio": "1", "advantage": "2", "epsilon": "0.2"},
        {"ratio": "1.1", "advantage": "1", "epsilon": "0.2"},
        {"ratio": "2", "advantage": "1", "epsilon": "0.2"},
        {"ratio": "0.5", "advantage": "-1", "epsilon": "0.2"},
    ]
    return dict(rng.choice(cases))


def solve_ppo(params: dict):
    result = ppo_clip(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("Unclipped", sp.latex(sp.sympify(result["unclipped"]["sstr"])), "r · A."),
        Step("Clipped", sp.latex(sp.sympify(result["clipped"]["sstr"])), "clip(r, 1−ε, 1+ε) · A."),
        Step("Objective", sp.latex(value), "min of the two surrogates."),
    ]
    return pack_number(
        value,
        prompt=(
            f"Compute the PPO clipped surrogate for ratio={params['ratio']}, "
            f"advantage={params['advantage']}, ε={params['epsilon']}."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


def sample_ratio(rng, difficulty: int) -> dict:
    del difficulty
    log_pi = rng.randint(0, 2)
    log_old = rng.randint(0, 2)
    return {"log_pi": log_pi, "log_pi_old": log_old}


def solve_ratio(params: dict):
    result = policy_ratio(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("Log difference", sp.latex(sp.Integer(params["log_pi"]) - sp.Integer(params["log_pi_old"])), "log π − log π_old."),
        Step("Ratio", sp.latex(value), "r = exp(log π − log π_old)."),
    ]
    return pack_number(
        value,
        prompt=(
            f"Compute the PPO policy ratio when log π={params['log_pi']} and log π_old={params['log_pi_old']}."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


def sample_kl_shape(rng, difficulty: int) -> dict:
    del difficulty
    reward = rng.randint(1, 5)
    beta = rng.choice([0, 1])
    kl = rng.randint(0, 3)
    return {"reward": reward, "beta": beta, "kl": kl}


def solve_kl_shape(params: dict):
    result = kl_penalty(params)
    value = sp.sympify(result["value"])
    steps = [
        Step("KL term", sp.latex(sp.Integer(params["beta"]) * sp.Integer(params["kl"])), "β · KL."),
        Step("Shaped reward", sp.latex(value), "R − β KL."),
    ]
    return pack_number(
        value,
        prompt=(
            f"Shape the reward R={params['reward']} with KL penalty β={params['beta']} and KL={params['kl']}."
        ),
        latex=sp.latex(value),
        steps=steps,
    )


GENERATORS = [
    Generator("rlhf_math", "bradley_terry_prob", "Bradley–Terry probability", "σ(r_w − r_l).", sample_bt_prob, solve_bt_prob),
    Generator("rlhf_math", "bradley_terry_loss", "Bradley–Terry loss", "−log σ(r_w − r_l).", sample_bt_loss, solve_bt_loss_gen),
    Generator("rlhf_math", "dpo_loss", "DPO loss", "Logistic DPO objective on a toy margin.", sample_dpo, solve_dpo),
    Generator("rlhf_math", "ppo_clip", "PPO clipped surrogate", "min(rA, clip(r)A).", sample_ppo, solve_ppo),
    Generator("rlhf_math", "policy_ratio", "Policy ratio", "exp(log π − log π_old).", sample_ratio, solve_ratio),
    Generator("rlhf_math", "kl_shaped_reward", "KL-shaped reward", "R − β KL.", sample_kl_shape, solve_kl_shape),
]
