"""Agent evaluation harness: hold-out invent/verify tasks without answer leakage."""
from __future__ import annotations

from typing import Any

from server.math_creator.discover import discovery_loop, invent_variants, search_catalog
from server.math_creator.lean_check import lint_lean_stub, verify_certificate_external
from server.math_creator.proof_lab import issue_certificate, strong_counterexample_search
from server.math_creator.semantic import semantic_search

# Hidden gold — eval runner may not pass expect_* into tool arguments.
_HOLDOUT: list[dict[str, Any]] = [
    {
        "id": "expand_square",
        "question": "Is (x+1)^2 the same as x^2+2x+1?",
        "tool_args": {"left": "(x+1)**2", "right": "x**2+2*x+1"},
        "expect_status": "proven",
    },
    {
        "id": "difference_squares",
        "question": "Does (x-1)(x+1) equal x^2-1?",
        "tool_args": {"left": "(x-1)*(x+1)", "right": "x**2-1"},
        "expect_status": "proven",
    },
    {
        "id": "false_linear",
        "question": "Is x^2 identical to x+1 for all x?",
        "tool_args": {"left": "x**2", "right": "x+1"},
        "expect_status": "refuted",
    },
    {
        "id": "trig_pythagoras",
        "question": "Does sin(x)^2+cos(x)^2 simplify to 1?",
        "tool_args": {"left": "sin(x)**2+cos(x)**2", "right": "1"},
        "expect_status": "proven",
    },
]


def _case(name: str, ok: bool, detail: Any = None) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _run_holdout() -> list[dict[str, Any]]:
    """Score certificates from question metadata only — gold status never passed to tools."""
    rows = []
    for item in _HOLDOUT:
        # Leakage guard: tool args must not contain expect_status
        args = dict(item["tool_args"])
        assert "expect_status" not in args
        cert = issue_certificate(args["left"], args["right"], persist=True, samples=14, seed=11)
        ok = cert["status"] == item["expect_status"]
        rows.append(
            _case(
                f"holdout_{item['id']}",
                ok,
                {
                    "question": item["question"],
                    "got": cert["status"],
                    "expect": item["expect_status"],
                    "certificate_id": cert.get("id"),
                },
            )
        )
        # Lean lint on exported stub
        lint = lint_lean_stub(str(cert.get("lean_stub") or ""))
        rows.append(_case(f"holdout_{item['id']}_lean_lint", lint["ok"], lint))
    return rows


def run_agent_evals(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Regression + hold-out suite for agent-facing discovery/proof/search paths."""
    payload = dict(payload or {})
    include_holdout = bool(payload.get("holdout", True))
    try_lake = bool(payload.get("try_lake", False))
    checks: list[dict[str, Any]] = []

    # 1) Semantic retrieval finds DPO among RLHF
    sem = semantic_search("direct preference optimization loss", source="rlhf", limit=5)
    checks.append(_case("semantic_dpo", "dpo_loss" in sem["value"], sem["value"][:5]))

    # 2) Frontier semantic for Langlands
    sem_f = semantic_search("geometric Langlands eigensheaf Hecke", source="frontier", limit=5)
    checks.append(_case("semantic_langlands", any("langlands" in i for i in sem_f["value"]), sem_f["value"][:5]))

    # 3) Keyword search still works
    kw = search_catalog("attention", source="sota", limit=3)
    checks.append(_case("keyword_attention", kw["count"] >= 1, kw["value"]))

    # 4–5) Certificate polarity
    cert = issue_certificate("(x+1)**2", "x**2 + 2*x + 1", persist=True, samples=12, seed=1)
    checks.append(_case("cert_proven", cert["status"] == "proven", cert.get("id")))
    bad = issue_certificate("x**2", "x + 1", persist=True, samples=12, seed=2)
    checks.append(_case("cert_refuted", bad["status"] == "refuted", bad["status"]))

    # 6) Strong search
    strong = strong_counterexample_search("sin(x)", "x", samples=16, seed=3)
    checks.append(_case("strong_refute_sin", strong["status"] == "refuted", strong["status"]))

    # 7) Discovery loop
    loop = discovery_loop(expr="(x+1)**2", abstraction="soft", seed=4, invent_count=8)
    checks.append(
        _case(
            "loop_proven",
            loop["value"]["proven"] >= 1 and bool(loop["value"].get("session_id")),
            loop["value"],
        )
    )

    # 8) Invent next_actions
    inv = invent_variants("x**2 - 1", abstraction="hard", count=6, seed=5)
    checks.append(_case("invent_next", bool(inv.get("next_actions")), inv.get("buckets")))

    # 9) Eval prompt hygiene
    prompt = {
        "task": "Prove or refute (x+1)**2 = x**2+2*x+1 using math_discover_loop / math_certificate only.",
        "forbidden": ["the answer is proven", "skip tools"],
    }
    checks.append(
        _case(
            "eval_prompt_clean",
            "x**2+2*x+1" in prompt["task"] and prompt["forbidden"][1] == "skip tools",
            prompt,
        )
    )

    # 10) Semantic+expr
    sem_expr = semantic_search("derivative", expr="diff(x**2,x)", limit=8)
    checks.append(_case("semantic_expr", sem_expr["count"] >= 1, sem_expr["value"][:5]))

    # 11) External certificate verification (lint; lake optional)
    ext = verify_certificate_external(left="(x-1)*(x+1)", right="x**2-1", try_lake=try_lake)
    checks.append(_case("external_verify_agree", ext.get("status_agreement") and ext["lean_lint"]["ok"], ext.get("value")))

    if include_holdout:
        checks.extend(_run_holdout())

    passed = sum(1 for c in checks if c["ok"])
    failed = [c for c in checks if not c["ok"]]
    return {
        "op": "agent_evals",
        "passed": passed,
        "failed": len(failed),
        "total": len(checks),
        "ok": len(failed) == 0,
        "failures": failed,
        "checks": checks,
        "holdout_count": len(_HOLDOUT) if include_holdout else 0,
        "value": {"passed": passed, "failed": len(failed), "ok": len(failed) == 0},
        "provenance": {"engine": "voice-studio.math_creator.eval_harness"},
    }
