"""RLHF / preference-optimization math for Voice Studio + Underkeel.

Exact (SymPy) when feasible: Bradley–Terry, DPO, PPO clip, GAE, KL penalties,
policy ratios, entropy bonuses, Best-of-N, RLOO — the formulas that show up in
reward modeling, PPO, DPO/IPO, and preference eval for LLMs and TTS adapters.
"""
from __future__ import annotations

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
    local_dict = {name: sp.symbols(name) for name in ("x", "y", "z", "t", "n", "k", "a", "b", "c", "r", "A", "V")}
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


def _num(value: Any) -> sp.Expr:
    if isinstance(value, sp.Expr):
        return sp.simplify(value)
    return sp.simplify(_parse(str(value)))


def _vec(value: Any) -> list[sp.Expr]:
    if isinstance(value, (list, tuple)):
        return [_num(x) for x in value]
    raise ValueError("expected a list of numbers/expressions")


def _seeded(seed: int | None) -> random.Random:
    if seed is None:
        seed = random.SystemRandom().randint(1, 1_000_000_000)
    return random.Random(int(seed))


FEATURES: list[dict[str, Any]] = [
    {
        "id": "bradley_terry",
        "n": 1,
        "title": "Bradley–Terry preference probability",
        "family": "Reward / preference",
        "formula": "P(y_w ≻ y_l) = σ(r_w − r_l)",
        "uses": ["reward model", "human prefs", "voice A/B"],
    },
    {
        "id": "bt_loss",
        "n": 2,
        "title": "Bradley–Terry pairwise loss",
        "family": "Reward / preference",
        "formula": "L = −log σ(r_w − r_l)",
        "uses": ["RM training", "preference datasets"],
    },
    {
        "id": "dpo_loss",
        "n": 3,
        "title": "DPO loss",
        "family": "Preference optimization",
        "formula": "L = −log σ(β[(log π_w−log π_ref_w) − (log π_l−log π_ref_l)])",
        "uses": ["DPO", "Underkeel prefs", "TTS preference"],
    },
    {
        "id": "ipo_loss",
        "n": 4,
        "title": "IPO squared loss",
        "family": "Preference optimization",
        "formula": "L = (logits_θ − 1/(2β))²",
        "uses": ["IPO", "stable pref opt"],
    },
    {
        "id": "policy_ratio",
        "n": 5,
        "title": "Importance / PPO policy ratio",
        "family": "PPO / on-policy",
        "formula": "r(θ) = π_θ(a|s) / π_old(a|s)",
        "uses": ["PPO", "off-policy correction"],
    },
    {
        "id": "ppo_clip",
        "n": 6,
        "title": "PPO clipped surrogate",
        "family": "PPO / on-policy",
        "formula": "L = min(rÂ, clip(r,1−ε,1+ε)Â)",
        "uses": ["PPO", "RLHF policy step"],
    },
    {
        "id": "gae",
        "n": 7,
        "title": "Generalized Advantage Estimation",
        "family": "Advantage",
        "formula": "Â_t = Σ (γλ)^l δ_{t+l}; δ = r + γV' − V",
        "uses": ["PPO", "actor-critic"],
    },
    {
        "id": "td_residual",
        "n": 8,
        "title": "TD residual δ_t",
        "family": "Advantage",
        "formula": "δ_t = r_t + γ V(s_{t+1}) − V(s_t)",
        "uses": ["GAE building block", "critics"],
    },
    {
        "id": "advantage_baseline",
        "n": 9,
        "title": "Reward − baseline advantage",
        "family": "Advantage",
        "formula": "A = R − b",
        "uses": ["REINFORCE", "RLOO", "BoN"],
    },
    {
        "id": "kl_penalty",
        "n": 10,
        "title": "RLHF KL penalty term",
        "family": "KL control",
        "formula": "R' = R − β KL(π ‖ π_ref)",
        "uses": ["PPO-RLHF", "stay near SFT"],
    },
    {
        "id": "kl_controller",
        "n": 11,
        "title": "Adaptive KL β controller",
        "family": "KL control",
        "formula": "β ← β · (1 ± α) toward KL_target",
        "uses": ["OpenAI KL controller", "stable RLHF"],
    },
    {
        "id": "entropy_bonus",
        "n": 12,
        "title": "Policy entropy bonus",
        "family": "Exploration",
        "formula": "L += c · H(π)",
        "uses": ["PPO entropy", "avoid collapse"],
    },
    {
        "id": "softmax_policy",
        "n": 13,
        "title": "Softmax categorical policy",
        "family": "Policy",
        "formula": "π(a) = softmax(z)_a",
        "uses": ["discrete actions", "token heads"],
    },
    {
        "id": "sequence_logprob",
        "n": 14,
        "title": "Sequence log-probability",
        "family": "Policy",
        "formula": "log π(y|x) = Σ_t log π(y_t | y_<t, x)",
        "uses": ["DPO inputs", "PPO likelihood"],
    },
    {
        "id": "reinforce_weight",
        "n": 15,
        "title": "REINFORCE gradient weight",
        "family": "Policy gradient",
        "formula": "∇J ≈ A · ∇ log π",
        "uses": ["vanilla PG", "toy RL"],
    },
    {
        "id": "best_of_n",
        "n": 16,
        "title": "Best-of-N expected max reward",
        "family": "Inference-time",
        "formula": "BoN: pick argmax_i R(y_i) among N samples",
        "uses": ["rejection sampling", "voice candidates"],
    },
    {
        "id": "rloo_baseline",
        "n": 17,
        "title": "RLOO leave-one-out baseline",
        "family": "Advantage",
        "formula": "b_i = mean_{j≠i} R_j; A_i = R_i − b_i",
        "uses": ["RLOO", "GRPO-style"],
    },
    {
        "id": "preference_accuracy",
        "n": 18,
        "title": "Preference ranking accuracy",
        "family": "Eval",
        "formula": "acc = 1[r_w > r_l] (or soft σ)",
        "uses": ["RM eval", "win-rate"],
    },
    {
        "id": "rlhf_catalog",
        "n": 19,
        "title": "RLHF formula catalog",
        "family": "Meta",
        "formula": "registry of RLHF/DPO/PPO formulas",
        "uses": ["agents", "cross-ref"],
    },
    {
        "id": "rlhf_harden",
        "n": 20,
        "title": "RLHF multi-path harden suite",
        "family": "Meta",
        "formula": "seed×seed + identities + edge rejects",
        "uses": ["CI", "smoke"],
    },
]


def feature_catalog() -> list[dict[str, Any]]:
    return [dict(item) for item in FEATURES]


def feature_ids() -> list[str]:
    return [item["id"] for item in FEATURES]


def rlhf_tool_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": item["id"],
            "group": "rlhf",
            "summary": f"{item['title']} — {item['formula']}",
            "family": item["family"],
            "n": item["n"],
        }
        for item in FEATURES
    ]


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------


def bradley_terry(payload: dict[str, Any]) -> dict[str, Any]:
    """1. P(win) = σ(r_w − r_l)."""
    rw = _num(payload.get("r_w", payload.get("reward_win", payload.get("rw"))))
    rl = _num(payload.get("r_l", payload.get("reward_lose", payload.get("rl"))))
    delta = sp.simplify(rw - rl)
    prob = sp.simplify(1 / (1 + sp.exp(-delta)))
    return {
        "op": "bradley_terry",
        "delta": _as_forms(delta),
        "prob": _as_forms(prob),
        "value": sp.sstr(prob),
    }


def bt_loss(payload: dict[str, Any]) -> dict[str, Any]:
    """2. −log σ(r_w − r_l)."""
    bt = bradley_terry(payload)
    prob = _parse(bt["value"])
    if prob <= 0:
        raise ValueError("BT probability must be positive")
    loss = sp.simplify(-sp.log(prob))
    return {
        "op": "bt_loss",
        "prob": bt["prob"],
        "loss": _as_forms(loss),
        "value": sp.sstr(loss),
    }


def dpo_loss(payload: dict[str, Any]) -> dict[str, Any]:
    """3. DPO logistic loss on implicit reward margins."""
    log_pw = _num(payload.get("log_pi_w", payload.get("logp_w")))
    log_pl = _num(payload.get("log_pi_l", payload.get("logp_l")))
    log_rw = _num(payload.get("log_ref_w", payload.get("logp_ref_w", 0)))
    log_rl = _num(payload.get("log_ref_l", payload.get("logp_ref_l", 0)))
    beta = _num(payload.get("beta", payload.get("β", "1")))
    if beta == 0:
        raise ValueError("beta must be nonzero")
    logits = sp.simplify(beta * ((log_pw - log_rw) - (log_pl - log_rl)))
    prob = sp.simplify(1 / (1 + sp.exp(-logits)))
    loss = sp.simplify(-sp.log(prob))
    return {
        "op": "dpo_loss",
        "beta": _as_forms(beta),
        "logits": _as_forms(logits),
        "prob": _as_forms(prob),
        "loss": _as_forms(loss),
        "value": sp.sstr(loss),
    }


def ipo_loss(payload: dict[str, Any]) -> dict[str, Any]:
    """4. IPO: (h_θ − 1/(2β))² where h is the same DPO logit / β margin."""
    log_pw = _num(payload.get("log_pi_w", payload.get("logp_w")))
    log_pl = _num(payload.get("log_pi_l", payload.get("logp_l")))
    log_rw = _num(payload.get("log_ref_w", payload.get("logp_ref_w", 0)))
    log_rl = _num(payload.get("log_ref_l", payload.get("logp_ref_l", 0)))
    beta = _num(payload.get("beta", "1"))
    if beta == 0:
        raise ValueError("beta must be nonzero")
    h = sp.simplify((log_pw - log_rw) - (log_pl - log_rl))
    target = sp.simplify(1 / (2 * beta))
    loss = sp.simplify((h - target) ** 2)
    return {
        "op": "ipo_loss",
        "h": _as_forms(h),
        "target": _as_forms(target),
        "loss": _as_forms(loss),
        "value": sp.sstr(loss),
    }


def policy_ratio(payload: dict[str, Any]) -> dict[str, Any]:
    """5. r = π / π_old (or exp(logπ − logπ_old))."""
    if payload.get("log_pi") is not None or payload.get("log_pi_old") is not None:
        log_pi = _num(payload.get("log_pi"))
        log_old = _num(payload.get("log_pi_old"))
        ratio = sp.simplify(sp.exp(log_pi - log_old))
    else:
        pi = _num(payload.get("pi", payload.get("prob")))
        pi_old = _num(payload.get("pi_old", payload.get("prob_old")))
        if pi_old == 0:
            raise ValueError("pi_old must be nonzero")
        ratio = sp.simplify(pi / pi_old)
    return {
        "op": "policy_ratio",
        "ratio": _as_forms(ratio),
        "value": sp.sstr(ratio),
    }


def ppo_clip(payload: dict[str, Any]) -> dict[str, Any]:
    """6. PPO clipped objective for one (ratio, advantage) pair."""
    ratio = _num(payload.get("ratio", payload.get("r")))
    if payload.get("ratio") is None and payload.get("r") is None:
        ratio = _parse(policy_ratio(payload)["value"])
    adv = _num(payload.get("advantage", payload.get("A", payload.get("adv"))))
    eps = _num(payload.get("epsilon", payload.get("eps", "0.2")))
    unclipped = sp.simplify(ratio * adv)
    clipped_ratio = sp.Min(sp.Max(ratio, 1 - eps), 1 + eps)
    clipped = sp.simplify(clipped_ratio * adv)
    # When A≥0 take min; when A<0 the clip logic still uses min of the two surrogates.
    objective = sp.simplify(sp.Min(unclipped, clipped))
    return {
        "op": "ppo_clip",
        "ratio": _as_forms(ratio),
        "advantage": _as_forms(adv),
        "epsilon": _as_forms(eps),
        "unclipped": _as_forms(unclipped),
        "clipped": _as_forms(clipped),
        "objective": _as_forms(objective),
        "value": sp.sstr(objective),
    }


def td_residual(payload: dict[str, Any]) -> dict[str, Any]:
    """8. δ = r + γ V_next − V."""
    r = _num(payload.get("r", payload.get("reward", 0)))
    gamma = _num(payload.get("gamma", payload.get("γ", "1")))
    v = _num(payload.get("v", payload.get("V", 0)))
    v_next = _num(payload.get("v_next", payload.get("V_next", 0)))
    done = bool(payload.get("done", False))
    bootstrap = sp.Integer(0) if done else sp.simplify(gamma * v_next)
    delta = sp.simplify(r + bootstrap - v)
    return {
        "op": "td_residual",
        "delta": _as_forms(delta),
        "value": sp.sstr(delta),
    }


def gae(payload: dict[str, Any]) -> dict[str, Any]:
    """7. Backward GAE over a trajectory of rewards and values."""
    rewards = _vec(payload.get("rewards", payload.get("r")))
    values = _vec(payload.get("values", payload.get("V")))
    if len(values) == len(rewards):
        # Append bootstrap 0 if not provided.
        values = list(values) + [sp.Integer(0)]
    if len(values) != len(rewards) + 1:
        raise ValueError("values length must be len(rewards) or len(rewards)+1 (bootstrap)")
    gamma = _num(payload.get("gamma", "0.99"))
    lam = _num(payload.get("lam", payload.get("lambda", "0.95")))
    dones = payload.get("dones")
    if dones is None:
        dones = [False] * len(rewards)
    else:
        dones = [bool(d) for d in dones]
        if len(dones) != len(rewards):
            raise ValueError("dones length must match rewards")
    advantages: list[sp.Expr] = [sp.Integer(0)] * len(rewards)
    gae_acc = sp.Integer(0)
    for t in reversed(range(len(rewards))):
        mask = sp.Integer(0) if dones[t] else sp.Integer(1)
        delta = sp.simplify(rewards[t] + gamma * values[t + 1] * mask - values[t])
        gae_acc = sp.simplify(delta + gamma * lam * mask * gae_acc)
        advantages[t] = gae_acc
    returns = [sp.simplify(advantages[t] + values[t]) for t in range(len(rewards))]
    return {
        "op": "gae",
        "gamma": _as_forms(gamma),
        "lambda": _as_forms(lam),
        "advantages": [_as_forms(a) for a in advantages],
        "returns": [_as_forms(r) for r in returns],
        "value": [sp.sstr(a) for a in advantages],
    }


def advantage_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    """9. A = R − b (scalar or vector)."""
    if isinstance(payload.get("rewards"), (list, tuple)) or isinstance(payload.get("R"), (list, tuple)):
        rewards = _vec(payload.get("rewards", payload.get("R")))
        if payload.get("baseline") is None and payload.get("b") is None:
            baseline = sp.simplify(sum(rewards) / len(rewards))
            advs = [sp.simplify(r - baseline) for r in rewards]
            return {
                "op": "advantage_baseline",
                "baseline": _as_forms(baseline),
                "advantages": [_as_forms(a) for a in advs],
                "value": [sp.sstr(a) for a in advs],
            }
        baseline = _num(payload.get("baseline", payload.get("b")))
        advs = [sp.simplify(r - baseline) for r in rewards]
        return {
            "op": "advantage_baseline",
            "baseline": _as_forms(baseline),
            "advantages": [_as_forms(a) for a in advs],
            "value": [sp.sstr(a) for a in advs],
        }
    reward = _num(payload.get("reward", payload.get("R")))
    baseline = _num(payload.get("baseline", payload.get("b", payload.get("V", 0))))
    adv = sp.simplify(reward - baseline)
    return {
        "op": "advantage_baseline",
        "advantage": _as_forms(adv),
        "value": sp.sstr(adv),
    }


def kl_penalty(payload: dict[str, Any]) -> dict[str, Any]:
    """10. Shaped reward R − β KL(π‖π_ref)."""
    reward = _num(payload.get("reward", payload.get("R", 0)))
    beta = _num(payload.get("beta", "0.1"))
    # KL from discrete lists or precomputed scalar.
    if payload.get("kl") is not None:
        kl = _num(payload["kl"])
    else:
        p = _vec(payload.get("p", payload.get("pi")))
        q = _vec(payload.get("q", payload.get("pi_ref", payload.get("ref"))))
        if len(p) != len(q):
            raise ValueError("p and q length mismatch")
        ps, qs = sp.simplify(sum(p)), sp.simplify(sum(q))
        if ps == 0 or qs == 0:
            raise ValueError("zero mass")
        p = [sp.simplify(x / ps) for x in p]
        q = [sp.simplify(x / qs) for x in q]
        terms = []
        for pi, qi in zip(p, q):
            if pi == 0:
                continue
            if qi == 0:
                raise ValueError("KL undefined")
            terms.append(pi * sp.log(pi / qi))
        kl = sp.simplify(sum(terms))
    shaped = sp.simplify(reward - beta * kl)
    return {
        "op": "kl_penalty",
        "kl": _as_forms(kl),
        "beta": _as_forms(beta),
        "shaped_reward": _as_forms(shaped),
        "value": sp.sstr(shaped),
    }


def kl_controller(payload: dict[str, Any]) -> dict[str, Any]:
    """11. Multiplicative adaptive KL controller."""
    beta = _num(payload.get("beta", "0.1"))
    kl = _num(payload.get("kl", payload.get("current_kl")))
    target = _num(payload.get("target", payload.get("kl_target", "0.01")))
    alpha = _num(payload.get("alpha", "0.1"))
    # Classic heuristic: if KL > 1.5 target increase β; if < target/1.5 decrease.
    hi = sp.simplify(sp.Rational(3, 2) * target)
    lo = sp.simplify(target / sp.Rational(3, 2))
    if kl > hi:
        beta_new = sp.simplify(beta * (1 + alpha))
        action = "increase"
    elif kl < lo:
        beta_new = sp.simplify(beta * (1 - alpha))
        action = "decrease"
    else:
        beta_new = beta
        action = "hold"
    return {
        "op": "kl_controller",
        "beta_in": _as_forms(beta),
        "beta_out": _as_forms(beta_new),
        "kl": _as_forms(kl),
        "target": _as_forms(target),
        "action": action,
        "value": sp.sstr(beta_new),
    }


def entropy_bonus(payload: dict[str, Any]) -> dict[str, Any]:
    """12. c · H(π) for a discrete policy."""
    probs = _vec(payload.get("p", payload.get("pi", payload.get("probs"))))
    total = sp.simplify(sum(probs))
    if total == 0:
        raise ValueError("zero mass")
    probs = [sp.simplify(p / total) for p in probs]
    terms = [p * sp.log(p) for p in probs if p != 0]
    entropy = sp.simplify(-sum(terms)) if terms else sp.Integer(0)
    coef = _num(payload.get("c", payload.get("coef", "0.01")))
    bonus = sp.simplify(coef * entropy)
    return {
        "op": "entropy_bonus",
        "entropy": _as_forms(entropy),
        "coef": _as_forms(coef),
        "bonus": _as_forms(bonus),
        "value": sp.sstr(bonus),
    }


def softmax_policy(payload: dict[str, Any]) -> dict[str, Any]:
    """13. Softmax policy from logits."""
    logits = _vec(payload.get("z", payload.get("logits")))
    weights = [sp.exp(z) for z in logits]
    denom = sum(weights)
    probs = [sp.simplify(w / denom) for w in weights]
    return {
        "op": "softmax_policy",
        "probs": [_as_forms(p) for p in probs],
        "value": [sp.sstr(p) for p in probs],
    }


def sequence_logprob(payload: dict[str, Any]) -> dict[str, Any]:
    """14. Sum of token log-probs (or log of token probs)."""
    if payload.get("log_probs") is not None:
        parts = _vec(payload["log_probs"])
        total = sp.simplify(sum(parts))
    else:
        probs = _vec(payload.get("probs", payload.get("token_probs")))
        if any(p <= 0 for p in probs):
            raise ValueError("token probabilities must be positive")
        parts = [sp.log(p) for p in probs]
        total = sp.simplify(sum(parts))
    return {
        "op": "sequence_logprob",
        "token_log_probs": [_as_forms(p) for p in parts],
        "logprob": _as_forms(total),
        "value": sp.sstr(total),
    }


def reinforce_weight(payload: dict[str, Any]) -> dict[str, Any]:
    """15. Scalar weight A (or R−b) multiplying ∇ log π."""
    if payload.get("advantage") is not None or payload.get("A") is not None:
        weight = _num(payload.get("advantage", payload.get("A")))
    elif payload.get("reward") is not None or payload.get("R") is not None:
        baseline_result = advantage_baseline(payload)
        raw = baseline_result["value"]
        weight = _parse(raw[0] if isinstance(raw, list) else raw)
    else:
        raise ValueError("provide advantage or reward(+baseline)")
    log_pi = payload.get("log_pi")
    out: dict[str, Any] = {
        "op": "reinforce_weight",
        "weight": _as_forms(weight),
        "value": sp.sstr(weight),
    }
    if log_pi is not None:
        surrogate = sp.simplify(weight * _num(log_pi))
        out["surrogate"] = _as_forms(surrogate)
        out["value"] = sp.sstr(surrogate)
    return out


def best_of_n(payload: dict[str, Any]) -> dict[str, Any]:
    """16. Argmax reward among N candidates (+ optional mean)."""
    rewards = _vec(payload.get("rewards", payload.get("R")))
    if not rewards:
        raise ValueError("rewards required")
    best = max(range(len(rewards)), key=lambda i: float(rewards[i].evalf()))
    mean = sp.simplify(sum(rewards) / len(rewards))
    return {
        "op": "best_of_n",
        "n": len(rewards),
        "best_index": best,
        "best_reward": _as_forms(rewards[best]),
        "mean_reward": _as_forms(mean),
        "value": {"best_index": best, "best_reward": sp.sstr(rewards[best])},
    }


def rloo_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    """17. Leave-one-out baselines and advantages."""
    rewards = _vec(payload.get("rewards", payload.get("R")))
    n = len(rewards)
    if n < 2:
        raise ValueError("RLOO needs at least 2 samples")
    baselines = []
    advantages = []
    for i in range(n):
        others = [rewards[j] for j in range(n) if j != i]
        b = sp.simplify(sum(others) / (n - 1))
        baselines.append(b)
        advantages.append(sp.simplify(rewards[i] - b))
    return {
        "op": "rloo_baseline",
        "baselines": [_as_forms(b) for b in baselines],
        "advantages": [_as_forms(a) for a in advantages],
        "value": [sp.sstr(a) for a in advantages],
    }


def preference_accuracy(payload: dict[str, Any]) -> dict[str, Any]:
    """18. Hard / soft preference accuracy for pairs."""
    # Accept list of {r_w, r_l} or parallel arrays.
    pairs = payload.get("pairs")
    if pairs is None:
        rw = _vec(payload.get("r_w", payload.get("rewards_win")))
        rl = _vec(payload.get("r_l", payload.get("rewards_lose")))
        if len(rw) != len(rl):
            raise ValueError("r_w and r_l length mismatch")
        pairs = [{"r_w": a, "r_l": b} for a, b in zip(rw, rl)]
    if not pairs:
        raise ValueError("pairs required")
    hard_hits = 0
    soft_sum = sp.Integer(0)
    details = []
    for pair in pairs:
        rw = _num(pair.get("r_w", pair.get("rw")))
        rl = _num(pair.get("r_l", pair.get("rl")))
        hard = 1 if rw > rl else 0
        soft = sp.simplify(1 / (1 + sp.exp(-(rw - rl))))
        hard_hits += hard
        soft_sum += soft
        details.append({"hard": hard, "soft": sp.sstr(soft), "delta": sp.sstr(rw - rl)})
    n = len(pairs)
    hard_acc = sp.Rational(hard_hits, n)
    soft_acc = sp.simplify(soft_sum / n)
    return {
        "op": "preference_accuracy",
        "n": n,
        "hard_accuracy": _as_forms(hard_acc),
        "soft_accuracy": _as_forms(soft_acc),
        "details": details,
        "value": {"hard": sp.sstr(hard_acc), "soft": sp.sstr(soft_acc)},
    }


def rlhf_catalog(_: dict[str, Any] | None = None) -> dict[str, Any]:
    """19. Catalog."""
    return {
        "op": "rlhf_catalog",
        "count": len(FEATURES),
        "features": feature_catalog(),
        "value": feature_ids(),
    }


def rlhf_harden(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """20. Multi-path harden suite for RLHF ops."""
    payload = payload or {}
    seeds = [int(s) for s in (payload.get("seeds") or [1, 2, 7, 99])]
    checks: list[dict[str, Any]] = []

    def ok(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(passed), "detail": detail})

    def eq(a: Any, b: Any) -> bool:
        return sp.simplify(sp.sympify(a) - sp.sympify(b)) == 0

    # BT: equal rewards → 1/2
    bt = bradley_terry({"r_w": 3, "r_l": 3})
    ok("bt_tie_half", eq(bt["value"], sp.Rational(1, 2)), bt["value"])

    # BT loss = −log(σ(δ))
    loss = bt_loss({"r_w": 2, "r_l": 0})
    expected = -sp.log(1 / (1 + sp.exp(-2)))
    ok("bt_loss_closed", eq(loss["value"], expected), loss["value"])

    # DPO: identical policy&ref → loss = −log(1/2) = log 2
    dpo = dpo_loss({"log_pi_w": 0, "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1})
    ok("dpo_neutral_log2", eq(dpo["value"], sp.log(2)), dpo["value"])

    # IPO target at β=1 is 1/2
    ipo = ipo_loss({"log_pi_w": sp.Rational(1, 2), "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1})
    ok("ipo_zero_at_target", eq(ipo["value"], 0), ipo["value"])

    # Policy ratio exp form
    pr = policy_ratio({"log_pi": 1, "log_pi_old": 0})
    ok("ratio_e", eq(pr["value"], sp.E), pr["value"])

    # PPO: A>0 and r inside clip → unclipped
    clip = ppo_clip({"ratio": "1.1", "advantage": "2", "epsilon": "0.2"})
    ok("ppo_inside_clip", eq(clip["value"], sp.Rational(11, 5)), clip["value"])

    # PPO: A>0 and r too large → clipped
    clip2 = ppo_clip({"ratio": "2", "advantage": "1", "epsilon": "0.2"})
    ok("ppo_clips_high", eq(clip2["value"], sp.Rational(6, 5)), clip2["value"])

    # TD residual
    td = td_residual({"r": 1, "gamma": 1, "v": 0, "v_next": 0})
    ok("td_simple", eq(td["value"], 1), td["value"])

    # GAE length
    g = gae({"rewards": [1, 0], "values": [0, 0, 0], "gamma": 1, "lam": 1})
    ok("gae_len", len(g["value"]) == 2, g["value"])

    # Advantage mean-zero when using empirical baseline
    ab = advantage_baseline({"rewards": [1, 3, 5]})
    mean_a = sp.simplify(sum(sp.sympify(x) for x in ab["value"]) / 3)
    ok("adv_mean_zero", mean_a == 0, ab["value"])

    # KL penalty: β=0 → shaped = R
    klp = kl_penalty({"reward": 5, "beta": 0, "kl": 3})
    ok("kl_beta0", eq(klp["value"], 5), klp["value"])

    # KL controller increase
    ctl = kl_controller({"beta": "0.1", "kl": "0.1", "target": "0.01", "alpha": "0.1"})
    ok("kl_ctrl_increase", ctl["action"] == "increase", ctl)

    # Entropy of uniform = log n
    ent = entropy_bonus({"p": [1, 1, 1, 1], "c": 1})
    ok("entropy_uniform", eq(ent["entropy"]["sstr"], sp.log(4)), ent["entropy"]["sstr"])

    # Softmax sums to 1
    pol = softmax_policy({"z": [0, 0, 0]})
    mass = sp.simplify(sum(sp.sympify(p) for p in pol["value"]))
    ok("softmax_mass", mass == 1, sp.sstr(mass))

    # Sequence logprob additivity
    seq = sequence_logprob({"probs": [sp.Rational(1, 2), sp.Rational(1, 2)]})
    ok("seq_logprob", eq(seq["value"], 2 * sp.log(sp.Rational(1, 2))), seq["value"])

    # Best-of-N
    bon = best_of_n({"rewards": [1, 7, 3]})
    ok("bon_argmax", bon["best_index"] == 1, bon["value"])

    # RLOO: equal rewards → A_i = 0
    rloo = rloo_baseline({"rewards": [2, 2, 2]})
    ok("rloo_equal_zero", all(eq(a, 0) for a in rloo["value"]), rloo["value"])

    # Preference accuracy
    pref = preference_accuracy({"r_w": [3, 1], "r_l": [1, 2]})
    ok("pref_hard_half", eq(pref["hard_accuracy"]["sstr"], sp.Rational(1, 2)), pref["value"])

    # Seed stability for BoN fixture via RNG create-style
    for seed in seeds:
        rng = _seeded(seed)
        rewards = [rng.randint(0, 10) for _ in range(5)]
        a = best_of_n({"rewards": rewards})
        b = best_of_n({"rewards": rewards})
        ok(f"bon_stable_{seed}", a["best_index"] == b["best_index"], a["value"])

    # Edge rejects
    try:
        policy_ratio({"pi": 1, "pi_old": 0})
        ok("ratio_zero_old_rejects", False)
    except ValueError:
        ok("ratio_zero_old_rejects", True)

    try:
        rloo_baseline({"rewards": [1]})
        ok("rloo_single_rejects", False)
    except ValueError:
        ok("rloo_single_rejects", True)

    try:
        dpo_loss({"log_pi_w": 0, "log_pi_l": 0, "beta": 0})
        ok("dpo_beta0_rejects", False)
    except ValueError:
        ok("dpo_beta0_rejects", True)

    # Catalog
    cat = rlhf_catalog()
    ok("catalog_20", cat["count"] == 20, cat["count"])

    # Mixed batch
    batch_ops = [
        ("bradley_terry", {"r_w": 1, "r_l": 0}),
        ("ppo_clip", {"ratio": "1", "advantage": "1", "epsilon": "0.2"}),
        ("gae", {"rewards": [1], "values": [0, 0], "gamma": 1, "lam": 1}),
        ("kl_penalty", {"reward": 1, "beta": "0.1", "p": [1, 1], "q": [1, 1]}),
    ]
    batch_ok = 0
    for name, pl in batch_ops:
        try:
            run_rlhf(name, pl)
            batch_ok += 1
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": f"batch_{name}", "ok": False, "detail": str(exc)})
    ok("mixed_batch", batch_ok == len(batch_ops), {"ok": batch_ok})

    passed = sum(1 for c in checks if c["ok"])
    failed = [c for c in checks if not c["ok"]]
    return {
        "op": "rlhf_harden",
        "passed": passed,
        "failed": len(failed),
        "total": len(checks),
        "ok": len(failed) == 0,
        "failures": failed,
        "checks": checks,
        "value": {"passed": passed, "failed": len(failed), "ok": len(failed) == 0},
    }


_HANDLERS = {
    "bradley_terry": bradley_terry,
    "bt_loss": bt_loss,
    "dpo_loss": dpo_loss,
    "ipo_loss": ipo_loss,
    "policy_ratio": policy_ratio,
    "ppo_clip": ppo_clip,
    "gae": gae,
    "td_residual": td_residual,
    "advantage_baseline": advantage_baseline,
    "kl_penalty": kl_penalty,
    "kl_controller": kl_controller,
    "entropy_bonus": entropy_bonus,
    "softmax_policy": softmax_policy,
    "sequence_logprob": sequence_logprob,
    "reinforce_weight": reinforce_weight,
    "best_of_n": best_of_n,
    "rloo_baseline": rloo_baseline,
    "preference_accuracy": preference_accuracy,
    "rlhf_catalog": rlhf_catalog,
    "rlhf_harden": rlhf_harden,
}


def run_rlhf(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    name = (op or "").strip().lower()
    if name not in _HANDLERS:
        known = ", ".join(sorted(_HANDLERS))
        raise ValueError(f"unknown rlhf op {op}; known: {known}")
    result = _HANDLERS[name](dict(payload or {}))
    result.setdefault("provenance", {"engine": "voice-studio.math_creator.rlhf", "feature": name})
    return result
