from __future__ import annotations

import asyncio
import concurrent.futures
import random
from typing import Any, Callable

from server.math_creator.cas import compute, tool_catalog
from server.math_creator.create_ops import create_object
from server.math_creator.discover import (
    abstract_expr,
    agent_playbook,
    conjecture_identity,
    cross_reference,
    discover_dispatch,
    discovery_loop,
    invent_problem,
    invent_variants,
    run_feature,
    search_catalog,
    session_add_conjecture,
    session_get,
    session_note,
    session_start,
    sessions_index,
)
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.eval_harness import run_agent_evals
from server.math_creator.extract import extract_expression, extract_problem
from server.math_creator.expanded import expanded_harden, expanded_qa, run_expanded
from server.math_creator.frontier import feature_ids as frontier_feature_ids
from server.math_creator.frontier import frontier_harden, run_frontier
from server.math_creator.lab_store import (
    certificate_export_jsonl,
    certificate_list,
    preference_export_jsonl,
    preference_list,
)
from server.math_creator.lean_check import run_lean_lite_verify, verify_certificate_external
from server.math_creator.preference_loop import discovery_preference_pair
from server.math_creator.studio import (
    JOURNEYS,
    replay_certificate,
    run_journey,
    run_journeys,
    studio_snapshot,
)
from server.math_creator.proof_lab import (
    issue_certificate,
    strong_counterexample_search,
    theorem_graph_assert,
    theorem_graph_close,
    theorem_graph_view,
)
from server.math_creator.rlhf import feature_ids as rlhf_feature_ids
from server.math_creator.rlhf import rlhf_harden, run_rlhf
from server.math_creator.semantic import semantic_search
from server.math_creator.sota import feature_ids, run_sota, sota_harden
from server.math_creator.verify_ops import verify_equivalence, verify_identity, verify_solution

Handler = Callable[[dict[str, Any]], dict[str, Any]]


def _openai_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def openai_tool_schemas() -> list[dict[str, Any]]:
    cas_ids = [item["id"] for item in tool_catalog() if item.get("group") in {"cas", "linalg", "render"}]
    return [
        _openai_tool(
            "math_playbook",
            "FIRST READ for agents: workflows for compute, catalog search, discovery, RLHF/SOTA, and research sessions.",
            {},
            [],
        ),
        _openai_tool(
            "math_search",
            "Keyword/regex search over 560+ formulas (SOTA/RLHF/expanded/frontier).",
            {
                "query": {"type": "string", "description": "Keyword or regex"},
                "source": {
                    "type": "string",
                    "enum": ["sota", "rlhf", "expanded", "frontier"],
                    "description": "Optional source filter",
                },
                "family": {"type": "string", "description": "Optional family filter"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            ["query"],
        ),
        _openai_tool(
            "math_semantic_search",
            "Semantic/AST cosine retrieval over the catalog (prefer for fuzzy research queries).",
            {
                "query": {"type": "string"},
                "expr": {"type": "string", "description": "Optional expression for AST features"},
                "source": {"type": "string", "enum": ["sota", "rlhf", "expanded", "frontier"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            ["query"],
        ),
        _openai_tool(
            "math_conjecture",
            "Propose left=right. Uses strong multi-domain counterexample search by default.",
            {
                "left": {"type": "string"},
                "right": {"type": "string"},
                "symbol": {"type": "string"},
                "samples": {"type": "integer", "minimum": 1, "maximum": 64},
                "seed": {"type": "integer"},
                "strong": {"type": "boolean"},
            },
            ["left", "right"],
        ),
        _openai_tool(
            "math_certificate",
            "Issue a persisted proof/refutation certificate + Lean 4 stub for left=right.",
            {
                "left": {"type": "string"},
                "right": {"type": "string"},
                "session_id": {"type": "string"},
                "samples": {"type": "integer"},
                "seed": {"type": "integer"},
                "persist": {"type": "boolean"},
            },
            ["left", "right"],
        ),
        _openai_tool(
            "math_theorem_graph",
            "View or extend the lemma/conjecture DAG. action=view|assert|close.",
            {
                "action": {"type": "string", "enum": ["view", "assert", "close"]},
                "session_id": {"type": "string"},
                "kind": {"type": "string"},
                "label": {"type": "string"},
                "status": {"type": "string"},
                "node_id": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "string"}},
                "payload": {"type": "object"},
                "limit": {"type": "integer"},
            },
            ["action"],
        ),
        _openai_tool(
            "math_sessions",
            "List persisted research sessions from SQLite lab store.",
            {"limit": {"type": "integer"}},
            [],
        ),
        _openai_tool(
            "math_agent_evals",
            "Run the agent evaluation harness including hold-out invent/verify tasks.",
            {
                "holdout": {"type": "boolean"},
                "try_lake": {"type": "boolean", "description": "Also run lake build if installed"},
            },
            [],
        ),
        _openai_tool(
            "math_certificate_verify",
            "Externally re-verify a certificate; Lean stub lint; lean_lite samples; optional lake.",
            {
                "cert_id": {"type": "string"},
                "left": {"type": "string"},
                "right": {"type": "string"},
                "try_lake": {"type": "boolean"},
                "try_lean_lite": {"type": "boolean"},
                "timeout_s": {"type": "integer"},
            },
            [],
        ),
        _openai_tool(
            "math_preference_loop",
            "Discovery → chosen/rejected speakables → persist DPO JSONL for Underkeel/RLHF.",
            {
                "expr": {"type": "string"},
                "query": {"type": "string"},
                "abstraction": {"type": "string", "enum": ["soft", "medium", "hard", "extreme"]},
                "seed": {"type": "integer"},
                "persist": {"type": "boolean"},
                "export": {"type": "boolean"},
            },
            [],
        ),
        _openai_tool(
            "math_preference_export",
            "List or export persisted preference pairs as DPO JSONL (math_lab/exports/preferences.jsonl).",
            {
                "session_id": {"type": "string"},
                "limit": {"type": "integer"},
                "list_only": {"type": "boolean"},
            },
            [],
        ),
        _openai_tool(
            "math_certificate_export",
            "List or export sealed certificates as JSONL (math_lab/exports/certificates.jsonl). Supports vault search via q/status.",
            {
                "session_id": {"type": "string"},
                "limit": {"type": "integer"},
                "q": {"type": "string", "description": "Filter by id / claim / status substring"},
                "status": {"type": "string"},
                "list_only": {"type": "boolean"},
            },
            [],
        ),
        _openai_tool(
            "math_lean_lite",
            "Stdlib-only Lean sample-point verify (native_decide); optional lake build without Mathlib.",
            {
                "left": {"type": "string"},
                "right": {"type": "string"},
                "status": {"type": "string"},
                "try_lake": {"type": "boolean"},
                "timeout_s": {"type": "integer"},
            },
            ["left", "right"],
        ),
        _openai_tool(
            "math_studio",
            "Atelier dashboard: vault counts, Underkeel brain, export paths, recent sessions.",
            {},
            [],
        ),
        _openai_tool(
            "math_journey",
            "Run a curated atelier journey (square/difference/trig1/cube/exp/log): discover → seal → lean_lite.",
            {
                "journey_id": {
                    "type": "string",
                    "description": "Journey id or label: " + ", ".join(j["id"] for j in JOURNEYS),
                },
                "certify": {"type": "boolean"},
                "lean_lite": {"type": "boolean"},
                "invent_count": {"type": "integer"},
                "seed": {"type": "integer"},
            },
            [],
        ),
        _openai_tool(
            "math_journeys",
            "Batch-run curated journeys (all if journey_ids omitted). lean_lite defaults off for speed.",
            {
                "journey_ids": {"type": "array", "items": {"type": "string"}},
                "certify": {"type": "boolean"},
                "lean_lite": {"type": "boolean"},
                "invent_count": {"type": "integer"},
                "seed": {"type": "integer"},
            },
            [],
        ),
        _openai_tool(
            "math_certificate_replay",
            "Load a sealed certificate back into ritual fields (expr/right/session).",
            {"cert_id": {"type": "string"}},
            ["cert_id"],
        ),
        _openai_tool(
            "math_invent_variants",
            "Mutate an expression into identity/family/transform/conjecture forms. Raise abstraction to go harder.",
            {
                "expr": {"type": "string"},
                "count": {"type": "integer", "minimum": 1, "maximum": 24},
                "seed": {"type": "integer"},
                "abstraction": {
                    "type": "string",
                    "enum": ["soft", "medium", "hard", "extreme"],
                    "description": "soft=rewrites; medium=families/transforms; hard=lift/holes; extreme=free functions/invariants",
                },
                "verify": {"type": "boolean"},
            },
            ["expr"],
        ),
        _openai_tool(
            "math_abstract",
            "Abstract an expression harder: lift constants, punch holes, free-function templates. Returns next_actions.",
            {
                "expr": {"type": "string"},
                "abstraction": {"type": "string", "enum": ["soft", "medium", "hard", "extreme"]},
                "seed": {"type": "integer"},
                "holes": {"type": "integer", "minimum": 1, "maximum": 4},
            },
            ["expr"],
        ),
        _openai_tool(
            "math_discover_loop",
            "PREFERRED new-math agent loop: search→abstract→invent→conjecture→session→next_actions.",
            {
                "expr": {"type": "string", "description": "Seed expression (or omit and use query)"},
                "query": {"type": "string", "description": "Catalog search query / topic"},
                "abstraction": {"type": "string", "enum": ["soft", "medium", "hard", "extreme"]},
                "seed": {"type": "integer"},
                "session_id": {"type": "string"},
                "auto_session": {"type": "boolean"},
                "invent_count": {"type": "integer", "minimum": 1, "maximum": 24},
            },
            [],
        ),
        _openai_tool(
            "math_invent_problem",
            "Synthesize a novel verified micro-problem (themes: identity|rlhf|attention|sum).",
            {
                "theme": {"type": "string"},
                "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
                "seed": {"type": "integer"},
            },
            [],
        ),
        _openai_tool(
            "math_cross_reference",
            "Cluster catalog hits by product use-case (Underkeel, Metal, TTS, NIAH, RLHF).",
            {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 50}},
            ["query"],
        ),
        _openai_tool(
            "math_run_feature",
            "Run any catalog feature by id (auto-routes sota|rlhf|expanded|cas).",
            {
                "feature_id": {"type": "string"},
                "payload": {"type": "object"},
            },
            ["feature_id"],
        ),
        _openai_tool(
            "math_session_start",
            "Start a provenance-backed research notebook for multi-step discovery.",
            {"title": {"type": "string"}, "goal": {"type": "string"}},
            [],
        ),
        _openai_tool(
            "math_session_get",
            "Fetch research session notes, findings, and open conjectures.",
            {"session_id": {"type": "string"}},
            ["session_id"],
        ),
        _openai_tool(
            "math_session_note",
            "Append a note/finding to a research session.",
            {
                "session_id": {"type": "string"},
                "note": {"type": "string"},
                "kind": {"type": "string", "enum": ["note", "finding", "conjecture", "identity", "refutation"]},
                "data": {"type": "object"},
            },
            ["session_id", "note"],
        ),
        _openai_tool(
            "math_session_conjecture",
            "Verify left=right inside a research session and log the outcome.",
            {
                "session_id": {"type": "string"},
                "left": {"type": "string"},
                "right": {"type": "string"},
                "symbol": {"type": "string"},
                "samples": {"type": "integer"},
                "seed": {"type": "integer"},
            },
            ["session_id", "left", "right"],
        ),
        _openai_tool(
            "math_discover",
            "Low-level discover dispatcher (search|conjecture|invent_variants|abstract|discovery_loop|session_*|playbook|catalog).",
            {
                "op": {"type": "string"},
                "payload": {"type": "object"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_compute",
            "Exact SymPy CAS compute (simplify|diff|integrate|matrix|…). For catalog features prefer math_run_feature.",
            {
                "op": {"type": "string", "enum": cas_ids, "description": "CAS operation id"},
                "payload": {"type": "object", "description": "Operation arguments (expr, symbol, matrix, ...)"},
                "tag": {"type": "string", "description": "Optional correlation id"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_extract",
            "Extract structured research features from an expression or generated problem.",
            {
                "expr": {"type": "string", "description": "Expression to analyze"},
                "problem": {"type": "object", "description": "Generated problem artifact"},
            },
            [],
        ),
        _openai_tool(
            "math_verify",
            "Verify equivalence, an identity, or a candidate solution.",
            {
                "mode": {"type": "string", "enum": ["equivalence", "identity", "solution"]},
                "left": {"type": "string"},
                "right": {"type": "string"},
                "expr": {"type": "string"},
                "equation": {"type": "string"},
                "symbol": {"type": "string"},
                "candidate": {"type": "string"},
            },
            ["mode"],
        ),
        _openai_tool(
            "math_create",
            "Synthesize a seeded research math object (polynomial, matrix, complex, NIAH, RoPE, ...).",
            {
                "kind": {
                    "type": "string",
                    "enum": [
                        "polynomial",
                        "matrix",
                        "rational",
                        "complex",
                        "identity_candidate",
                        "niah_fixture",
                        "attention_toy",
                        "rope_pair",
                        "leverage_matrix",
                        "tensor_sketch",
                        "nystrom_kernel",
                        "flash_blocksize",
                        "preference_pair",
                        "dpo_pair",
                        "ppo_step",
                        "gae_trajectory",
                        "best_of_n",
                        "rloo_batch",
                        "preference_eval",
                    ],
                },
                "seed": {"type": "integer"},
                "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
                "params": {"type": "object"},
            },
            ["kind"],
        ),
        _openai_tool(
            "math_generate",
            "Generate a seeded, verified math problem corpus with optional feature extraction.",
            {
                "domains": {"type": "array", "items": {"type": "string"}},
                "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
                "seed": {"type": "integer"},
                "count": {"type": "integer", "minimum": 1, "maximum": 64},
                "composition_depth": {"type": "integer", "minimum": 1, "maximum": 3},
                "include_extract": {"type": "boolean"},
            },
            [],
        ),
        _openai_tool(
            "math_domains",
            "List available math domains and generator kinds.",
            {},
            [],
        ),
        _openai_tool(
            "math_sota",
            "Run one of the 20 SOTA algorithmic math features (attention, RoPE, MIPS, sketch, KL/MI, harden).",
            {
                "op": {"type": "string", "enum": feature_ids(), "description": "SOTA feature id"},
                "payload": {"type": "object", "description": "Feature-specific arguments"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_sota_harden",
            "Run the multi-path harden suite (seeds, mass checks, mixed batch, edge rejects).",
            {
                "seeds": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional seed list for NIAH stability checks",
                }
            },
            [],
        ),
        _openai_tool(
            "math_rlhf",
            "Run one of the 20 RLHF features (Bradley–Terry, DPO, PPO clip, GAE, KL control, BoN, RLOO).",
            {
                "op": {"type": "string", "enum": rlhf_feature_ids(), "description": "RLHF feature id"},
                "payload": {"type": "object", "description": "Feature-specific arguments"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_rlhf_harden",
            "Run the RLHF harden suite (identities, clip edges, seed stability, rejects).",
            {
                "seeds": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional seeds for stability checks",
                }
            },
            [],
        ),
        _openai_tool(
            "math_frontier",
            "Run a frontier research math toy (Geometric Langlands, derived AG/AKSZ, HoTT, mirror, modular, p-adic, …).",
            {
                "op": {"type": "string", "enum": frontier_feature_ids(), "description": "Frontier feature id"},
                "payload": {"type": "object", "description": "Feature-specific arguments"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_frontier_harden",
            "Harden suite for frontier identities (Weyl, Eisenstein–Δ, Bott, Hopf, Ramanujan τ, …).",
            {
                "seeds": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional seeds for stability checks",
                }
            },
            [],
        ),
        _openai_tool(
            "math_expanded",
            "Run one of 500 expanded math features (algebra, calculus, linalg, probability, ML, …). "
            "List ids via GET /api/math/expanded.",
            {
                "op": {
                    "type": "string",
                    "description": "Expanded feature id (family__slug), e.g. calculus__diff_x2_at_3",
                },
                "payload": {"type": "object", "description": "Optional overrides of default fixture"},
            },
            ["op"],
        ),
        _openai_tool(
            "math_expanded_harden",
            "Harden-check all 500 expanded features against exact expected answers.",
            {"limit": {"type": "integer", "description": "Optional cap for smoke subsets"}},
            [],
        ),
        _openai_tool(
            "math_expanded_qa",
            "Q/A test all 500 expanded features (question → exact answer check).",
            {"limit": {"type": "integer", "description": "Optional cap for smoke subsets"}},
            [],
        ),
    ]


def _handle_compute(args: dict[str, Any]) -> dict[str, Any]:
    return compute(str(args.get("op", "")), dict(args.get("payload") or {}))


def _handle_extract(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("expr"):
        return extract_expression(str(args["expr"]))
    if args.get("problem"):
        return extract_problem(dict(args["problem"]))
    raise ValueError("provide expr or problem")


def _handle_verify(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode", "")).lower()
    if mode == "equivalence":
        return verify_equivalence(str(args["left"]), str(args["right"]))
    if mode == "identity":
        return verify_identity(str(args["expr"]))
    if mode == "solution":
        return verify_solution(str(args["equation"]), str(args.get("symbol") or "x"), str(args["candidate"]))
    raise ValueError("mode must be equivalence|identity|solution")


def _handle_create(args: dict[str, Any]) -> dict[str, Any]:
    seed = int(args["seed"]) if args.get("seed") is not None else 0
    if seed == 0:
        seed = random.SystemRandom().randint(1, 1_000_000_000)
    return create_object(
        str(args["kind"]),
        seed=seed,
        difficulty=int(args.get("difficulty") or 3),
        params=dict(args.get("params") or {}),
    )


def _handle_generate(args: dict[str, Any]) -> dict[str, Any]:
    seed = int(args["seed"]) if args.get("seed") is not None else random.SystemRandom().randint(1, 1_000_000_000)
    batch = generate_batch(
        domains=list(args.get("domains") or []),
        difficulty=int(args.get("difficulty") or 3),
        seed=seed,
        count=int(args.get("count") or 4),
        composition_depth=int(args.get("composition_depth") or 1),
    )
    if args.get("include_extract"):
        for problem in batch["problems"]:
            problem["extract"] = extract_problem(problem)
    return batch


def _handle_domains(_: dict[str, Any]) -> dict[str, Any]:
    catalog = list_domains()
    return {"domains": catalog, "count": len(catalog), "kinds": sum(len(d["kinds"]) for d in catalog)}


def _handle_sota(args: dict[str, Any]) -> dict[str, Any]:
    return run_sota(str(args.get("op", "")), dict(args.get("payload") or {}))


def _handle_sota_harden(args: dict[str, Any]) -> dict[str, Any]:
    return sota_harden(dict(args or {}))


def _handle_rlhf(args: dict[str, Any]) -> dict[str, Any]:
    return run_rlhf(str(args.get("op", "")), dict(args.get("payload") or {}))


def _handle_rlhf_harden(args: dict[str, Any]) -> dict[str, Any]:
    return rlhf_harden(dict(args or {}))


def _handle_frontier(args: dict[str, Any]) -> dict[str, Any]:
    return run_frontier(str(args.get("op", "")), dict(args.get("payload") or {}))


def _handle_frontier_harden(args: dict[str, Any]) -> dict[str, Any]:
    return frontier_harden(dict(args or {}))


def _handle_expanded(args: dict[str, Any]) -> dict[str, Any]:
    return run_expanded(str(args.get("op", "")), dict(args.get("payload") or {}))


def _handle_expanded_harden(args: dict[str, Any]) -> dict[str, Any]:
    return expanded_harden(dict(args or {}))


def _handle_expanded_qa(args: dict[str, Any]) -> dict[str, Any]:
    return expanded_qa(dict(args or {}))


def _handle_playbook(_: dict[str, Any]) -> dict[str, Any]:
    return agent_playbook()


def _handle_search(args: dict[str, Any]) -> dict[str, Any]:
    return search_catalog(
        str(args.get("query", "")),
        source=args.get("source"),
        family=args.get("family"),
        limit=int(args.get("limit") or 20),
    )


def _handle_semantic_search(args: dict[str, Any]) -> dict[str, Any]:
    return semantic_search(
        str(args.get("query", "")),
        source=args.get("source"),
        limit=int(args.get("limit") or 15),
        expr=args.get("expr"),
    )


def _handle_conjecture(args: dict[str, Any]) -> dict[str, Any]:
    if bool(args.get("strong", True)):
        return strong_counterexample_search(
            str(args["left"]),
            str(args["right"]),
            samples=int(args.get("samples") or 16),
            seed=args.get("seed"),
            symbols=[str(args["symbol"])] if args.get("symbol") else None,
        )
    return conjecture_identity(
        str(args["left"]),
        str(args["right"]),
        symbol=str(args.get("symbol") or "x"),
        samples=int(args.get("samples") or 8),
        seed=args.get("seed"),
    )


def _handle_certificate(args: dict[str, Any]) -> dict[str, Any]:
    return issue_certificate(
        str(args["left"]),
        str(args["right"]),
        session_id=args.get("session_id"),
        seed=args.get("seed"),
        samples=int(args.get("samples") or 24),
        persist=bool(args.get("persist", True)),
    )


def _handle_theorem_graph(args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action") or "view").lower()
    if action == "view":
        return theorem_graph_view(session_id=args.get("session_id"), limit=int(args.get("limit") or 200))
    if action == "assert":
        return theorem_graph_assert(
            session_id=str(args["session_id"]),
            kind=str(args.get("kind") or "lemma"),
            label=str(args.get("label") or ""),
            status=str(args.get("status") or "open"),
            payload=dict(args.get("payload") or {}),
            depends_on=list(args.get("depends_on") or []),
        )
    if action == "close":
        return theorem_graph_close(str(args["node_id"]), str(args.get("status") or "proven"))
    raise ValueError("action must be view|assert|close")


def _handle_sessions(args: dict[str, Any]) -> dict[str, Any]:
    return sessions_index(limit=int(args.get("limit") or 50))


def _handle_agent_evals(args: dict[str, Any]) -> dict[str, Any]:
    return run_agent_evals(
        {
            "holdout": bool(args.get("holdout", True)),
            "try_lake": bool(args.get("try_lake", False)),
        }
    )


def _handle_certificate_verify(args: dict[str, Any]) -> dict[str, Any]:
    return verify_certificate_external(
        cert_id=args.get("cert_id"),
        left=args.get("left"),
        right=args.get("right"),
        try_lake=bool(args.get("try_lake", False)),
        try_lean_lite=bool(args.get("try_lean_lite", True)),
        timeout_s=int(args.get("timeout_s") or 120),
    )


def _handle_preference_loop(args: dict[str, Any]) -> dict[str, Any]:
    return discovery_preference_pair(
        expr=args.get("expr"),
        query=args.get("query"),
        abstraction=str(args.get("abstraction") or "hard"),
        seed=args.get("seed"),
        persist=bool(args.get("persist", True)),
        export=bool(args.get("export", True)),
    )


def _handle_preference_export(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("list_only"):
        rows = preference_list(session_id=args.get("session_id"), limit=int(args.get("limit") or 100))
        return {"preferences": rows, "count": len(rows), "value": {"count": len(rows)}}
    return preference_export_jsonl(
        session_id=args.get("session_id"),
        limit=int(args.get("limit") or 5000),
    )


def _handle_certificate_export(args: dict[str, Any]) -> dict[str, Any]:
    limit = int(args.get("limit") or 2000)
    session_id = args.get("session_id") or None
    q = args.get("q") or None
    status = args.get("status") or None
    if args.get("list_only") or q or status:
        rows = certificate_list(session_id=session_id, limit=min(limit, 200), q=q, status=status)
        return {"certificates": rows, "count": len(rows), "value": {"count": len(rows)}}
    return certificate_export_jsonl(session_id=session_id, limit=limit)


def _handle_lean_lite(args: dict[str, Any]) -> dict[str, Any]:
    left = str(args.get("left") or "")
    right = str(args.get("right") or "")
    if not left or not right:
        raise ValueError("left and right required")
    return run_lean_lite_verify(
        left,
        right,
        status=args.get("status"),
        try_lake=bool(args.get("try_lake", True)),
        timeout_s=int(args.get("timeout_s") or 180),
    )


def _handle_studio(_args: dict[str, Any]) -> dict[str, Any]:
    # Always isolate the async snapshot so FastAPI/tool callers stay sync-safe.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, studio_snapshot()).result()


def _handle_journey(args: dict[str, Any]) -> dict[str, Any]:
    return run_journey(
        str(args.get("journey_id") or args.get("id") or "square"),
        certify=bool(args.get("certify", True)),
        lean_lite=bool(args.get("lean_lite", True)),
        invent_count=int(args.get("invent_count") or 6),
        seed=args.get("seed"),
    )


def _handle_journeys(args: dict[str, Any]) -> dict[str, Any]:
    raw = args.get("journey_ids") or args.get("ids") or []
    if isinstance(raw, str):
        ids = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        ids = [str(p) for p in list(raw)]
    return run_journeys(
        ids or None,
        certify=bool(args.get("certify", True)),
        lean_lite=bool(args.get("lean_lite", False)),
        invent_count=int(args.get("invent_count") or 4),
        seed=args.get("seed"),
    )


def _handle_certificate_replay(args: dict[str, Any]) -> dict[str, Any]:
    cert_id = str(args.get("cert_id") or args.get("id") or "")
    if not cert_id:
        raise ValueError("cert_id required")
    return replay_certificate(cert_id)


def _handle_invent_variants(args: dict[str, Any]) -> dict[str, Any]:
    return invent_variants(
        str(args.get("expr", "")),
        seed=args.get("seed"),
        count=int(args.get("count") or 6),
        abstraction=str(args.get("abstraction") or "medium"),
        verify=bool(args.get("verify", True)),
    )


def _handle_abstract(args: dict[str, Any]) -> dict[str, Any]:
    return abstract_expr(
        str(args.get("expr", "")),
        abstraction=str(args.get("abstraction") or "hard"),
        seed=args.get("seed"),
        holes=args.get("holes"),
    )


def _handle_discover_loop(args: dict[str, Any]) -> dict[str, Any]:
    return discovery_loop(
        expr=args.get("expr"),
        query=args.get("query"),
        abstraction=str(args.get("abstraction") or "hard"),
        seed=args.get("seed"),
        session_id=args.get("session_id"),
        auto_session=bool(args.get("auto_session", True)),
        invent_count=int(args.get("invent_count") or args.get("count") or 8),
    )


def _handle_invent_problem(args: dict[str, Any]) -> dict[str, Any]:
    return invent_problem(
        theme=str(args.get("theme") or "identity"),
        seed=args.get("seed"),
        difficulty=int(args.get("difficulty") or 3),
    )


def _handle_cross_reference(args: dict[str, Any]) -> dict[str, Any]:
    return cross_reference(str(args.get("query", "")), limit=int(args.get("limit") or 12))


def _handle_run_feature(args: dict[str, Any]) -> dict[str, Any]:
    return run_feature(str(args.get("feature_id") or args.get("id") or ""), dict(args.get("payload") or {}))


def _handle_session_start(args: dict[str, Any]) -> dict[str, Any]:
    return session_start(title=args.get("title"), goal=args.get("goal"))


def _handle_session_get(args: dict[str, Any]) -> dict[str, Any]:
    return session_get(str(args.get("session_id") or args.get("id") or ""))


def _handle_session_note(args: dict[str, Any]) -> dict[str, Any]:
    return session_note(
        str(args["session_id"]),
        str(args.get("note") or ""),
        kind=str(args.get("kind") or "note"),
        data=dict(args.get("data") or {}),
    )


def _handle_session_conjecture(args: dict[str, Any]) -> dict[str, Any]:
    return session_add_conjecture(
        str(args["session_id"]),
        str(args["left"]),
        str(args["right"]),
        symbol=str(args.get("symbol") or "x"),
        samples=int(args.get("samples") or 8),
        seed=args.get("seed"),
    )


def _handle_discover(args: dict[str, Any]) -> dict[str, Any]:
    return discover_dispatch(str(args.get("op") or ""), dict(args.get("payload") or args))


_HANDLERS: dict[str, Handler] = {
    "math_playbook": _handle_playbook,
    "math_search": _handle_search,
    "math_semantic_search": _handle_semantic_search,
    "math_conjecture": _handle_conjecture,
    "math_certificate": _handle_certificate,
    "math_theorem_graph": _handle_theorem_graph,
    "math_sessions": _handle_sessions,
    "math_agent_evals": _handle_agent_evals,
    "math_certificate_verify": _handle_certificate_verify,
    "math_preference_loop": _handle_preference_loop,
    "math_preference_export": _handle_preference_export,
    "math_certificate_export": _handle_certificate_export,
    "math_lean_lite": _handle_lean_lite,
    "math_studio": _handle_studio,
    "math_journey": _handle_journey,
    "math_journeys": _handle_journeys,
    "math_certificate_replay": _handle_certificate_replay,
    "math_invent_variants": _handle_invent_variants,
    "math_abstract": _handle_abstract,
    "math_discover_loop": _handle_discover_loop,
    "math_invent_problem": _handle_invent_problem,
    "math_cross_reference": _handle_cross_reference,
    "math_run_feature": _handle_run_feature,
    "math_session_start": _handle_session_start,
    "math_session_get": _handle_session_get,
    "math_session_note": _handle_session_note,
    "math_session_conjecture": _handle_session_conjecture,
    "math_discover": _handle_discover,
    "math_compute": _handle_compute,
    "math_extract": _handle_extract,
    "math_verify": _handle_verify,
    "math_create": _handle_create,
    "math_generate": _handle_generate,
    "math_domains": _handle_domains,
    "math_sota": _handle_sota,
    "math_sota_harden": _handle_sota_harden,
    "math_rlhf": _handle_rlhf,
    "math_rlhf_harden": _handle_rlhf_harden,
    "math_frontier": _handle_frontier,
    "math_frontier_harden": _handle_frontier_harden,
    "math_expanded": _handle_expanded,
    "math_expanded_harden": _handle_expanded_harden,
    "math_expanded_qa": _handle_expanded_qa,
}


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    handler = _HANDLERS.get(name)
    if handler is None:
        known = ", ".join(sorted(_HANDLERS))
        raise ValueError(f"unknown tool {name}; known: {known}")
    result = handler(dict(arguments or {}))
    return {
        "tool": name,
        "ok": True,
        "result": result,
        "provenance": {"engine": "voice-studio.math_creator", "interface": "openai_tools"},
    }


def tool_names() -> list[str]:
    return sorted(_HANDLERS)
