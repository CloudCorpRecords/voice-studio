"""Voice Studio Math Creator — MCP server (stdio).

Exposes curated, agent-friendly tools + resources + prompts for research math,
catalog search, conjecture/verification, and RLHF/SOTA ops.

Run:
  python -m server.math_creator.mcp_server

Cursor: see .cursor/mcp.json
"""
from __future__ import annotations

import json
import random
import sys
from typing import Any

# Ensure repo root on path when launched as a subprocess from Cursor.
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp.server.fastmcp import FastMCP

from server.math_creator.cas import compute, tool_catalog
from server.math_creator.discover import (
    abstract_expr,
    agent_playbook,
    conjecture_identity,
    cross_reference,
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
    unified_catalog,
)
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.eval_harness import run_agent_evals
from server.math_creator.frontier import run_frontier
from server.math_creator.lab_store import (
    certificate_export_jsonl,
    certificate_list,
    preference_export_jsonl,
    preference_list,
)
from server.math_creator.lean_check import run_lean_lite_verify, verify_certificate_external
from server.math_creator.preference_loop import discovery_preference_pair
from server.math_creator.proof_lab import issue_certificate, strong_counterexample_search, theorem_graph_view
from server.math_creator.rlhf import run_rlhf
from server.math_creator.semantic import semantic_search
from server.math_creator.sota import run_sota
from server.math_creator.studio import (
    JOURNEYS,
    replay_certificate,
    run_journey,
    run_journeys,
    studio_snapshot,
)
from server.math_creator.verify_ops import verify_equivalence, verify_identity, verify_solution

mcp = FastMCP(
    "voice-studio-math",
    instructions=(
        "Voice Studio Math Creator: exact SymPy CAS + 560+ formula features "
        "(SOTA, RLHF, 500 expanded, 26 frontier: Langlands/derived AG/HoTT/AKSZ) "
        "plus discovery tools for inventing new math. Prefer math_discover_loop; "
        "raise abstraction soft→extreme. Check provenance and status fields."
    ),
)


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, default=str)


# ---------------------------------------------------------------------------
# Resources (host-loaded context)
# ---------------------------------------------------------------------------


@mcp.resource("math://playbook")
def resource_playbook() -> str:
    """Agent playbook: workflows, return contract, MCP usage."""
    return _json(agent_playbook())


@mcp.resource("math://catalog/index")
def resource_catalog_index() -> str:
    """Compact catalog index (id, source, family, title)."""
    rows = [
        {"id": r["id"], "source": r["source"], "family": r.get("family"), "title": r.get("title")}
        for r in unified_catalog()
    ]
    return _json({"count": len(rows), "features": rows})


@mcp.resource("math://domains")
def resource_domains() -> str:
    """Problem-generator domains available via math_generate."""
    return _json({"domains": list_domains()})


@mcp.resource("math://cas/tools")
def resource_cas_tools() -> str:
    """CAS / compute op catalog."""
    return _json({"tools": tool_catalog()})


# ---------------------------------------------------------------------------
# Tools (model-invoked)
# ---------------------------------------------------------------------------


@mcp.tool()
def math_playbook() -> str:
    """Read the agent playbook: how to explore, discover, and verify math here."""
    return _json(agent_playbook())


@mcp.tool()
def math_search(query: str, source: str | None = None, family: str | None = None, limit: int = 20) -> str:
    """Keyword/regex search over 560+ catalog formulas. Use before inventing."""
    return _json(search_catalog(query, source=source, family=family, limit=limit))


@mcp.tool()
def math_semantic_search(query: str, source: str | None = None, expr: str | None = None, limit: int = 15) -> str:
    """Semantic/AST cosine retrieval — prefer for fuzzy research queries."""
    return _json(semantic_search(query, source=source, limit=limit, expr=expr))


@mcp.tool()
def math_compute(op: str, payload_json: str = "{}") -> str:
    """Run a CAS op (simplify, diff, integrate, matrix, …) or any catalog feature id."""
    payload = json.loads(payload_json or "{}")
    try:
        # Prefer catalog dispatch for feature ids; else CAS.
        if op in {r["id"] for r in unified_catalog()} or "__" in op:
            return _json(run_feature(op, payload))
        return _json(compute(op, payload))
    except Exception as exc:  # noqa: BLE001
        return _json({"ok": False, "error": str(exc), "op": op})


@mcp.tool()
def math_verify(mode: str, left: str | None = None, right: str | None = None, expr: str | None = None, equation: str | None = None, symbol: str = "x", candidate: str | None = None) -> str:
    """Verify equivalence, an identity, or a candidate solution. mode=equivalence|identity|solution."""
    mode_l = mode.lower()
    if mode_l == "equivalence":
        return _json(verify_equivalence(left or "", right or ""))
    if mode_l == "identity":
        return _json(verify_identity(expr or ""))
    if mode_l == "solution":
        return _json(verify_solution(equation or "", symbol, candidate or ""))
    return _json({"ok": False, "error": "mode must be equivalence|identity|solution"})


@mcp.tool()
def math_conjecture(left: str, right: str, symbol: str = "x", samples: int = 16, seed: int | None = None) -> str:
    """Propose left=right with strong multi-domain counterexample search."""
    return _json(
        strong_counterexample_search(
            left, right, samples=samples, seed=seed, symbols=[symbol] if symbol else None
        )
    )


@mcp.tool()
def math_certificate(left: str, right: str, session_id: str = "", samples: int = 24, seed: int | None = None) -> str:
    """Issue persisted proof/refutation certificate + Lean 4 stub."""
    return _json(issue_certificate(left, right, session_id=session_id or None, samples=samples, seed=seed))


@mcp.tool()
def math_theorem_graph(session_id: str = "", limit: int = 200) -> str:
    """View the lemma/conjecture theorem graph DAG."""
    return _json(theorem_graph_view(session_id=session_id or None, limit=limit))


@mcp.tool()
def math_sessions(limit: int = 50) -> str:
    """List persisted research sessions from SQLite."""
    return _json(sessions_index(limit=limit))


@mcp.tool()
def math_agent_evals(holdout: bool = True, try_lake: bool = False) -> str:
    """Run agent evaluation harness including hold-out invent/verify tasks."""
    return _json(run_agent_evals({"holdout": holdout, "try_lake": try_lake}))


@mcp.tool()
def math_journey(
    journey_id: str = "square",
    certify: bool = True,
    lean_lite: bool = True,
    invent_count: int = 6,
    seed: int | None = None,
) -> str:
    """One-shot curated journey (square/difference/trig1/cube/exp/log)."""
    known = ", ".join(j["id"] for j in JOURNEYS)
    try:
        return _json(
            run_journey(
                journey_id,
                certify=certify,
                lean_lite=lean_lite,
                invent_count=invent_count,
                seed=seed,
            )
        )
    except ValueError as exc:
        return _json({"ok": False, "error": str(exc), "known": known})


@mcp.tool()
def math_journeys(
    journey_ids_csv: str = "",
    certify: bool = True,
    lean_lite: bool = False,
    invent_count: int = 4,
    seed: int | None = None,
) -> str:
    """Batch-run curated journeys (comma ids, or all when empty)."""
    ids = [p.strip() for p in journey_ids_csv.split(",") if p.strip()]
    return _json(
        run_journeys(
            ids or None,
            certify=certify,
            lean_lite=lean_lite,
            invent_count=invent_count,
            seed=seed,
        )
    )


@mcp.tool()
def math_certificate_replay(cert_id: str) -> str:
    """Load a sealed certificate into ritual fields."""
    try:
        return _json(replay_certificate(cert_id))
    except ValueError as exc:
        return _json({"ok": False, "error": str(exc)})


@mcp.tool()
async def math_studio() -> str:
    """Atelier dashboard: vault counts, Underkeel brain, export paths, recent sessions."""
    return _json(await studio_snapshot())


@mcp.tool()
def math_certificate_verify(
    cert_id: str = "",
    left: str = "",
    right: str = "",
    try_lake: bool = False,
    try_lean_lite: bool = True,
    timeout_s: int = 120,
) -> str:
    """Externally re-verify a certificate; Lean stub lint; lean_lite; optional Mathlib lake."""
    return _json(
        verify_certificate_external(
            cert_id=cert_id or None,
            left=left or None,
            right=right or None,
            try_lake=try_lake,
            try_lean_lite=try_lean_lite,
            timeout_s=timeout_s,
        )
    )


@mcp.tool()
def math_preference_loop(
    expr: str = "",
    query: str = "",
    abstraction: str = "hard",
    seed: int | None = None,
    persist: bool = True,
    export: bool = True,
) -> str:
    """Discovery → chosen/rejected → persist DPO JSONL for Underkeel/RLHF."""
    return _json(
        discovery_preference_pair(
            expr=expr or None,
            query=query or None,
            abstraction=abstraction,
            seed=seed,
            persist=persist,
            export=export,
        )
    )


@mcp.tool()
def math_preference_export(session_id: str = "", limit: int = 5000, list_only: bool = False) -> str:
    """Export or list persisted preference pairs (DPO JSONL)."""
    if list_only:
        rows = preference_list(session_id=session_id or None, limit=limit)
        return _json({"preferences": rows, "count": len(rows)})
    return _json(preference_export_jsonl(session_id=session_id or None, limit=limit))


@mcp.tool()
def math_certificate_export(
    session_id: str = "",
    limit: int = 2000,
    q: str = "",
    status: str = "",
    list_only: bool = False,
) -> str:
    """Export sealed certificates to JSONL, or list/filter the vault (q / status)."""
    if list_only or q or status:
        rows = certificate_list(
            session_id=session_id or None,
            limit=min(limit, 200),
            q=q or None,
            status=status or None,
        )
        return _json({"certificates": rows, "count": len(rows)})
    return _json(certificate_export_jsonl(session_id=session_id or None, limit=limit))


@mcp.tool()
def math_lean_lite(
    left: str,
    right: str,
    status: str = "",
    try_lake: bool = True,
    timeout_s: int = 180,
) -> str:
    """Stdlib-only Lean sample verify (native_decide); optional lake without Mathlib."""
    return _json(
        run_lean_lite_verify(
            left,
            right,
            status=status or None,
            try_lake=try_lake,
            timeout_s=timeout_s,
        )
    )


@mcp.tool()
def math_invent_variants(
    expr: str,
    count: int = 6,
    seed: int | None = None,
    abstraction: str = "medium",
    verify: bool = True,
) -> str:
    """Mutate an expression. abstraction=soft|medium|hard|extreme (harder = more abstract)."""
    return _json(invent_variants(expr, seed=seed, count=count, abstraction=abstraction, verify=verify))


@mcp.tool()
def math_abstract(expr: str, abstraction: str = "hard", seed: int | None = None, holes: int | None = None) -> str:
    """Abstract harder: lift constants, punch holes, free-function templates. Returns next_actions."""
    return _json(abstract_expr(expr, abstraction=abstraction, seed=seed, holes=holes))


@mcp.tool()
def math_discover_loop(
    expr: str = "",
    query: str = "",
    abstraction: str = "hard",
    seed: int | None = None,
    session_id: str = "",
    auto_session: bool = True,
    invent_count: int = 8,
) -> str:
    """PREFERRED new-math loop: search→abstract→invent→conjecture→session→next_actions."""
    return _json(
        discovery_loop(
            expr=expr or None,
            query=query or None,
            abstraction=abstraction,
            seed=seed,
            session_id=session_id or None,
            auto_session=auto_session,
            invent_count=invent_count,
        )
    )


@mcp.tool()
def math_invent_problem(theme: str = "identity", difficulty: int = 3, seed: int | None = None) -> str:
    """Synthesize a novel verified micro-problem (identity|rlhf|attention|sum)."""
    return _json(invent_problem(theme=theme, difficulty=difficulty, seed=seed))


@mcp.tool()
def math_cross_reference(query: str, limit: int = 12) -> str:
    """Cluster catalog hits by product use (Underkeel, Metal, TTS, NIAH, RLHF, …)."""
    return _json(cross_reference(query, limit=limit))


@mcp.tool()
def math_run_sota(op: str, payload_json: str = "{}") -> str:
    """Run a SOTA feature (attention, RoPE, MIPS, sketch, KL/MI, harden, …)."""
    return _json(run_sota(op, json.loads(payload_json or "{}")))


@mcp.tool()
def math_run_rlhf(op: str, payload_json: str = "{}") -> str:
    """Run an RLHF feature (Bradley–Terry, DPO, PPO clip, GAE, KL control, BoN, …)."""
    return _json(run_rlhf(op, json.loads(payload_json or "{}")))


@mcp.tool()
def math_run_frontier(op: str, payload_json: str = "{}") -> str:
    """Run a frontier research toy (Langlands, derived AG, HoTT, AKSZ, modular, p-adic, …)."""
    return _json(run_frontier(op, json.loads(payload_json or "{}")))


@mcp.tool()
def math_generate(domains_csv: str = "", difficulty: int = 3, seed: int | None = None, count: int = 4) -> str:
    """Generate seeded verified problems. domains_csv e.g. 'rlhf_math,sota_math,algebra'."""
    domains = [d.strip() for d in domains_csv.split(",") if d.strip()]
    use_seed = seed if seed is not None else random.SystemRandom().randint(1, 1_000_000_000)
    batch = generate_batch(
        domains=domains,
        difficulty=difficulty,
        seed=use_seed,
        count=count,
        composition_depth=1,
    )
    return _json(batch)


@mcp.tool()
def math_session_start(title: str = "", goal: str = "") -> str:
    """Start a provenance-backed research notebook session for multi-step discovery."""
    return _json(session_start(title=title or None, goal=goal or None))


@mcp.tool()
def math_session_get(session_id: str) -> str:
    """Fetch a research session notebook (notes, findings, open conjectures)."""
    return _json(session_get(session_id))


@mcp.tool()
def math_session_note(session_id: str, note: str, kind: str = "note") -> str:
    """Append a note/finding to a research session. kind=note|finding|conjecture|identity|refutation."""
    return _json(session_note(session_id, note, kind=kind))


@mcp.tool()
def math_session_conjecture(session_id: str, left: str, right: str, symbol: str = "x", samples: int = 8, seed: int | None = None) -> str:
    """Add and verify a conjecture inside a research session."""
    return _json(session_add_conjecture(session_id, left, right, symbol=symbol, samples=samples, seed=seed))


# ---------------------------------------------------------------------------
# Prompts (user-invoked templates)
# ---------------------------------------------------------------------------


@mcp.prompt()
def discover_identity(expression: str, abstraction: str = "hard") -> str:
    """Guide an agent to invent and verify identities around an expression."""
    return (
        "You are using Voice Studio Math Creator via MCP.\n"
        f"Starting expression: {expression}\n"
        f"Abstraction: {abstraction} (soft|medium|hard|extreme)\n\n"
        "1. Prefer math_discover_loop(expr, abstraction=...) for the full new-math loop.\n"
        "2. Or manually: math_abstract → math_invent_variants(abstraction=...) → math_conjecture.\n"
        "3. Follow next_actions; raise abstraction when stuck.\n"
        "4. Use math_session_get on the returned session_id for provenance.\n"
        "5. math_cross_reference for Underkeel/RLHF/TTS reuse.\n"
        "Return a short research brief with proven identities, open conjectures, and hardest form."
    )


@mcp.prompt()
def rlhf_lab(question: str) -> str:
    """Work an RLHF/preference math question with exact tools."""
    return (
        "Use Voice Studio Math RLHF tools.\n"
        f"Question: {question}\n\n"
        "1. math_search(query, source='rlhf') to find the right op.\n"
        "2. math_run_rlhf(op, payload_json) for the exact computation.\n"
        "3. math_verify if comparing two forms.\n"
        "Explain the formula and the numeric/symbolic result for an engineer."
    )


@mcp.prompt()
def underkeel_kernel_math(topic: str) -> str:
    """Map a kernel / long-context topic to SOTA formulas and fixtures."""
    return (
        "You are bridging Underkeel kernels and Voice Studio Math.\n"
        f"Topic: {topic}\n\n"
        "1. math_search the topic (attention, RoPE, NIAH, MIPS, sketch).\n"
        "2. math_run_sota on the best feature with a tiny fixture.\n"
        "3. math_cross_reference to list Metal / eval reuse.\n"
        "4. Optionally math_invent_problem(theme='attention').\n"
        "Deliver: formula, fixture JSON, and how to unit-test a kernel against it."
    )


@mcp.prompt()
def frontier_research(topic: str, abstraction: str = "hard") -> str:
    """Explore a frontier pure-math topic with catalog toys + discovery loop."""
    return (
        "Use Voice Studio Math frontier + discovery tools.\n"
        f"Topic: {topic}\n"
        f"Abstraction: {abstraction}\n\n"
        "1. math_search(query, source='frontier') for matching research toys.\n"
        "2. math_run_frontier(op, payload_json) on the best hit.\n"
        "3. math_discover_loop(query=topic, abstraction=...) to invent/verify nearby claims.\n"
        "4. Follow next_actions; raise abstraction if stuck.\n"
        "Return: which frontier feature applied, exact value, open conjectures, and research notes."
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
