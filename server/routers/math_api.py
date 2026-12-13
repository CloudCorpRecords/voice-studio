from __future__ import annotations

import json
import random
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from server.config import settings
from server.math_creator.agent_tools import dispatch_tool, openai_tool_schemas, tool_names
from server.math_creator.cas import compute, tool_catalog
from server.math_creator.create_ops import create_object
from server.math_creator.dataset import list_packs, load_dataset, load_pack, write_dataset
from server.math_creator.discover import agent_playbook, discover_dispatch, discovery_loop, unified_catalog
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.eval_harness import run_agent_evals
from server.math_creator.exporting import write_pack
from server.math_creator.extract import extract_expression, extract_problem
from server.math_creator.expanded import expanded_harden, expanded_qa, run_expanded
from server.math_creator.expanded import feature_catalog as expanded_feature_catalog
from server.math_creator.expanded import feature_ids as expanded_feature_ids
from server.math_creator.frontier import feature_catalog as frontier_feature_catalog
from server.math_creator.frontier import feature_ids as frontier_feature_ids
from server.math_creator.frontier import frontier_harden, run_frontier
from server.math_creator.lab_store import (
    certificate_export_jsonl,
    certificate_get,
    certificate_list,
    db_path,
    preference_export_jsonl,
    preference_list,
    preference_save,
    session_list,
)
from server.services import underkeel_client
from server.math_creator.lean_check import (
    lean_toolchain_available,
    run_lean_lite_verify,
    verify_certificate_external,
)
from server.math_creator.preference_loop import discovery_preference_pair
from server.math_creator.proof_lab import issue_certificate, theorem_graph_view
from server.math_creator.studio import (
    JOURNEYS,
    replay_certificate,
    run_journey,
    run_journeys,
    studio_snapshot,
)
from server.math_creator.rlhf import feature_catalog as rlhf_feature_catalog
from server.math_creator.rlhf import feature_ids as rlhf_feature_ids
from server.math_creator.rlhf import rlhf_harden, run_rlhf
from server.math_creator.semantic import semantic_search
from server.math_creator.sota import feature_catalog, feature_ids, run_sota, sota_harden
from server.math_creator.verify_ops import verify_equivalence, verify_identity, verify_solution

router = APIRouter(prefix="/api/math", tags=["math"])

_LESSON_SYSTEM = (
    "You teach one math problem out loud for a voice clone. "
    "Use plain spoken English in 4 to 8 sentences. "
    "No markdown, no LaTeX, no bullet lists, and no stage directions. "
    "State the problem, the key move, and the final answer."
)

_AGENT_SYSTEM = (
    "You are a research math assistant consuming Voice Studio Math Creator JSON. "
    "Return concise, actionable analysis. Prefer equations and next computations "
    "an agent can issue via /api/math/compute or /api/math/extract."
)


class GenerateRequest(BaseModel):
    domains: list[str] = Field(default_factory=list)
    difficulty: int = Field(default=3, ge=1, le=5)
    seed: int | None = None
    count: int = Field(default=4, ge=1, le=64)
    composition_depth: int = Field(default=1, ge=1, le=3)
    include_extract: bool = False


class ProblemBody(BaseModel):
    problem: dict


class BatchBody(BaseModel):
    problems: list[dict] = Field(default_factory=list)


class ComputeRequest(BaseModel):
    op: str = Field(..., description="CAS op id from /api/math/tools")
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = Field(default=None, description="Optional client correlation id")


class ExtractRequest(BaseModel):
    expr: str | None = None
    problem: dict | None = None


class VerifyRequest(BaseModel):
    mode: str = Field(..., description="equivalence | identity | solution")
    left: str | None = None
    right: str | None = None
    expr: str | None = None
    equation: str | None = None
    symbol: str | None = "x"
    candidate: str | None = None


class CreateRequest(BaseModel):
    kind: str
    seed: int | None = None
    difficulty: int = Field(default=3, ge=1, le=5)
    params: dict[str, Any] = Field(default_factory=dict)


class BatchOp(BaseModel):
    op: str
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class BatchRequest(BaseModel):
    ops: list[BatchOp] = Field(default_factory=list, max_length=64)


class AgentAskRequest(BaseModel):
    question: str
    context: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None


class ToolCallRequest(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class DatasetRequest(BaseModel):
    domains: list[str] = Field(default_factory=list)
    difficulty: int = Field(default=3, ge=1, le=5)
    seed: int | None = None
    count: int = Field(default=8, ge=1, le=64)
    composition_depth: int = Field(default=1, ge=1, le=3)
    include_extract: bool = True
    name: str | None = None


class SotaRequest(BaseModel):
    op: str = Field(..., description="SOTA feature id from GET /api/math/sota")
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class SotaHardenRequest(BaseModel):
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 7, 99, 12345])


class SotaBatchRequest(BaseModel):
    ops: list[SotaRequest] = Field(default_factory=list, max_length=64)


class RlhfRequest(BaseModel):
    op: str = Field(..., description="RLHF feature id from GET /api/math/rlhf")
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class RlhfHardenRequest(BaseModel):
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 7, 99])


class RlhfBatchRequest(BaseModel):
    ops: list[RlhfRequest] = Field(default_factory=list, max_length=64)


class ExpandedRequest(BaseModel):
    op: str = Field(..., description="Expanded feature id from GET /api/math/expanded")
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class ExpandedHardenRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1, le=500)


class ExpandedBatchRequest(BaseModel):
    ops: list[ExpandedRequest] = Field(default_factory=list, max_length=500)


class FrontierRequest(BaseModel):
    op: str = Field(..., description="Frontier feature id from GET /api/math/frontier")
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class FrontierHardenRequest(BaseModel):
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 7, 99])


class FrontierBatchRequest(BaseModel):
    ops: list[FrontierRequest] = Field(default_factory=list, max_length=64)


class DiscoverRequest(BaseModel):
    op: str = Field(
        ...,
        description=(
            "search|conjecture|invent_variants|abstract|discovery_loop|cross_reference|invent_problem|"
            "run_feature|session_start|session_get|session_note|session_conjecture|playbook|catalog"
        ),
    )
    payload: dict[str, Any] = Field(default_factory=dict)
    tag: str | None = None


class DiscoverLoopRequest(BaseModel):
    expr: str | None = None
    query: str | None = None
    abstraction: str = Field(default="hard", description="soft|medium|hard|extreme")
    seed: int | None = None
    session_id: str | None = None
    auto_session: bool = True
    invent_count: int = Field(default=8, ge=1, le=24)
    tag: str | None = None


class AbstractRequest(BaseModel):
    expr: str
    abstraction: str = Field(default="hard", description="soft|medium|hard|extreme")
    seed: int | None = None
    holes: int | None = Field(default=None, ge=1, le=4)
    tag: str | None = None


class SemanticRequest(BaseModel):
    query: str
    expr: str | None = None
    source: str | None = None
    limit: int = Field(default=15, ge=1, le=50)
    tag: str | None = None


class CertificateRequest(BaseModel):
    left: str
    right: str
    session_id: str | None = None
    samples: int = Field(default=24, ge=4, le=64)
    seed: int | None = None
    persist: bool = True
    tag: str | None = None


class DiscoverSpeakRequest(BaseModel):
    brief: dict[str, Any] | None = None
    expr: str | None = None
    query: str | None = None
    abstraction: str = "hard"
    seed: int | None = None
    tag: str | None = None


class CertificateVerifyRequest(BaseModel):
    cert_id: str | None = None
    left: str | None = None
    right: str | None = None
    try_lake: bool = False
    try_lean_lite: bool = True
    timeout_s: int = Field(default=120, ge=10, le=600)
    tag: str | None = None


class PreferenceLoopRequest(BaseModel):
    expr: str | None = None
    query: str | None = None
    abstraction: str = "hard"
    seed: int | None = None
    persist: bool = True
    export: bool = True
    tag: str | None = None


class PreferenceSaveRequest(BaseModel):
    chosen: str
    rejected: str
    session_id: str | None = None
    prompt: str | None = None
    reward_chosen: float = 2.0
    reward_rejected: float = -1.0
    source: str = "human_duel"
    tag: str | None = None


class EvalsRequest(BaseModel):
    holdout: bool = True
    try_lake: bool = False


def _seed(value: int | None) -> int:
    return value if value is not None else random.SystemRandom().randint(1, 1_000_000_000)


@router.get("")
@router.get("/")
def manifesto():
    """Agent-first capability document for the math research tool."""
    domains = list_domains()
    return {
        "name": "Voice Studio Math Creator",
        "role": "agent-first research math tool",
        "version": "1.8.0",
        "priority": "agent-first",
        "summary": (
            "Agent-native research math lab: SymPy CAS, 560+ features, persisted sessions, "
            "proof certificates + Lean hooks, /studio one-click journeys + vault search + seal replay, "
            "math_journey / math_journeys, preference duels → Underkeel packs, certificate JSONL, MCP."
        ),
        "journeys": [{"id": j["id"], "label": j["label"]} for j in JOURNEYS],
        "lab_db": str(db_path()),
        "lean": lean_toolchain_available(),
        "domains": [{"id": d["id"], "title": d["title"], "kinds": len(d["kinds"])} for d in domains],
        "sota_features": feature_catalog(),
        "rlhf_features": rlhf_feature_catalog(),
        "frontier_features": frontier_feature_catalog(),
        "expanded_features_count": len(expanded_feature_ids()),
        "frontier_features_count": len(frontier_feature_ids()),
        "catalog_count": len(unified_catalog()),
        "playbook": "/api/math/playbook",
        "mcp": {
            "stdio": "python -m server.math_creator.mcp_server",
            "cursor_config": ".cursor/mcp.json",
        },
        "tools": tool_catalog(),
        "agent_tools": tool_names(),
        "endpoints": {
            "GET /api/math": "This manifesto",
            "GET /api/math/domains": "Problem generator catalog",
            "GET /api/math/tools": "CAS / compute catalog",
            "GET /api/math/tools/openai": "OpenAI/Underkeel function-calling schemas",
            "POST /api/math/tools/call": "Execute one agent tool by name+arguments",
            "POST /api/math/compute": "Symbolic / matrix / SOTA / RLHF computation",
            "POST /api/math/extract": "Structured feature extraction",
            "POST /api/math/verify": "Equivalence / identity / solution checks",
            "POST /api/math/create": "Synthesize research objects (poly, NIAH, DPO pairs, PPO, …)",
            "POST /api/math/generate": "Seeded verified problem corpora",
            "POST /api/math/dataset": "Generate + persist a research corpus (manifest + NDJSON)",
            "GET /api/math/packs": "Index exported packs and datasets",
            "GET /api/math/packs/{id}": "Load one exported pack",
            "GET /api/math/datasets/{id}": "Load one dataset manifest",
            "POST /api/math/batch": "Batch compute ops",
            "GET /api/math/sota": "Catalog of 20 SOTA algorithmic features",
            "POST /api/math/sota": "Run one SOTA feature",
            "POST /api/math/sota/batch": "Batch SOTA features (isolates errors)",
            "POST /api/math/sota/harden": "Multi-seed / multi-path harden suite",
            "GET /api/math/rlhf": "Catalog of 20 RLHF / preference features",
            "POST /api/math/rlhf": "Run one RLHF feature",
            "POST /api/math/rlhf/batch": "Batch RLHF features (isolates errors)",
            "POST /api/math/rlhf/harden": "RLHF harden suite",
            "GET /api/math/expanded": "Catalog of 500 expanded math features",
            "POST /api/math/expanded": "Run one expanded feature",
            "POST /api/math/expanded/batch": "Batch expanded features",
            "POST /api/math/expanded/harden": "Harden all 500 expanded features",
            "POST /api/math/expanded/qa": "Q/A test all 500 expanded features",
            "GET /api/math/frontier": "Catalog of 26 frontier research math features",
            "POST /api/math/frontier": "Run one frontier feature",
            "POST /api/math/frontier/batch": "Batch frontier features",
            "POST /api/math/frontier/harden": "Frontier identity harden suite",
            "GET /api/math/playbook": "Agent playbook (read first)",
            "POST /api/math/discover": "Discovery ops: search/conjecture/invent/abstract/loop/session",
            "POST /api/math/discover/loop": "Preferred new-math agent loop with next_actions",
            "POST /api/math/abstract": "Abstract expression harder (soft|medium|hard|extreme)",
            "POST /api/math/semantic": "Semantic/AST catalog retrieval",
            "POST /api/math/certificate": "Issue proof/refutation certificate + Lean stub",
            "GET /api/math/certificates": "List certificates",
            "GET /api/math/sessions": "List persisted research sessions",
            "GET /api/math/graph": "Theorem graph (lemma/conjecture DAG)",
            "POST /api/math/evals": "Agent evaluation harness (hold-out)",
            "POST /api/math/certificate/verify": "External re-verify + Lean stub lint (+ optional lake)",
            "POST /api/math/discover/speak": "Speakable lesson from a discovery brief",
            "POST /api/math/discover/preference": "Discovery → preference pair → RLHF toys",
            "GET /api/math/catalog": "Unified catalog index (560+)",
            "POST /api/math/agent": "Underkeel analysis over math JSON context",
            "POST /api/math/export": "Persist JSON+TeX+speak pack",
            "POST /api/math/export-batch": "Persist many packs",
            "POST /api/math/lesson": "Spoken lesson script",
        },
        "contract": {
            "answers": "exact when possible (SymPy)",
            "reproducibility": "seeded PRNG for create/generate/dataset/sota/rlhf/expanded",
            "artifacts": "JSON first; LaTeX and speakable as projections",
            "agent_interface": "OpenAI tools + MCP stdio (voice-studio-math)",
            "discovery": "discover_loop + abstraction ladder for creating and verifying new math",
            "abstraction": "soft|medium|hard|extreme",
            "sota": f"{len(feature_ids())} algorithmic features with harden suite",
            "rlhf": f"{len(rlhf_feature_ids())} RLHF/preference features with harden suite",
            "expanded": f"{len(expanded_feature_ids())} expanded features with harden + Q/A",
            "frontier": f"{len(frontier_feature_ids())} frontier research toys with harden suite",
        },
    }


@router.get("/playbook")
def playbook_route():
    return agent_playbook()


@router.get("/studio")
async def studio_status_route():
    """Atelier dashboard: vault counts, Lean, Underkeel, export paths."""
    return await studio_snapshot()


class JourneyBody(BaseModel):
    journey_id: str = "square"
    certify: bool = True
    lean_lite: bool = True
    invent_count: int = 6
    seed: int | None = None


class JourneysBody(BaseModel):
    journey_ids: list[str] = Field(default_factory=list)
    certify: bool = True
    lean_lite: bool = False
    invent_count: int = 4
    seed: int | None = None


@router.post("/journey")
def journey_route(body: JourneyBody):
    try:
        return run_journey(
            body.journey_id,
            certify=body.certify,
            lean_lite=body.lean_lite,
            invent_count=body.invent_count,
            seed=body.seed,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/journeys")
def journeys_route(body: JourneysBody):
    return run_journeys(
        body.journey_ids or None,
        certify=body.certify,
        lean_lite=body.lean_lite,
        invent_count=body.invent_count,
        seed=body.seed,
    )


@router.get("/certificates/{cert_id}/replay")
def certificate_replay_route(cert_id: str):
    try:
        return replay_certificate(cert_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/catalog")
def catalog_route(limit: int = 100, source: str | None = None):
    rows = unified_catalog()
    if source:
        rows = [r for r in rows if r["source"] == source]
    limit = max(1, min(limit, 700))
    return {
        "count": len(rows),
        "returned": min(limit, len(rows)),
        "features": rows[:limit],
        "sources": {"sota": 20, "rlhf": 20, "expanded": 500, "frontier": 26},
    }


@router.post("/discover")
def discover_route(body: DiscoverRequest):
    started = time.perf_counter()
    try:
        result = discover_dispatch(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"discover failed: {exc}") from exc
    if isinstance(result, dict):
        result["tag"] = body.tag
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/discover/loop")
def discover_loop_route(body: DiscoverLoopRequest):
    started = time.perf_counter()
    try:
        result = discover_dispatch(
            "discovery_loop",
            {
                "expr": body.expr,
                "query": body.query,
                "abstraction": body.abstraction,
                "seed": body.seed,
                "session_id": body.session_id,
                "auto_session": body.auto_session,
                "invent_count": body.invent_count,
            },
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"discover loop failed: {exc}") from exc
    if isinstance(result, dict):
        result["tag"] = body.tag
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/abstract")
def abstract_route(body: AbstractRequest):
    started = time.perf_counter()
    try:
        result = discover_dispatch(
            "abstract",
            {
                "expr": body.expr,
                "abstraction": body.abstraction,
                "seed": body.seed,
                "holes": body.holes,
            },
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"abstract failed: {exc}") from exc
    if isinstance(result, dict):
        result["tag"] = body.tag
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/semantic")
def semantic_route(body: SemanticRequest):
    started = time.perf_counter()
    try:
        result = semantic_search(body.query, source=body.source, limit=body.limit, expr=body.expr)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/certificate")
def certificate_route(body: CertificateRequest):
    started = time.perf_counter()
    try:
        result = issue_certificate(
            body.left,
            body.right,
            session_id=body.session_id,
            seed=body.seed,
            samples=body.samples,
            persist=body.persist,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"certificate failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.get("/certificates")
def certificates_index(
    session_id: str | None = None,
    limit: int = 50,
    q: str | None = None,
    status: str | None = None,
):
    rows = certificate_list(session_id=session_id, limit=limit, q=q, status=status)
    return {
        "count": len(rows),
        "certificates": rows,
        "lab_db": str(db_path()),
        "q": q,
        "status": status,
    }


@router.post("/certificates/export")
def certificates_export_route(session_id: str | None = None, limit: int = 2000):
    return certificate_export_jsonl(session_id=session_id, limit=limit)


@router.get("/certificates/{cert_id}")
def certificate_detail(cert_id: str):
    cert = certificate_get(cert_id)
    if not cert:
        raise HTTPException(404, f"unknown certificate {cert_id}")
    return cert


@router.get("/sessions")
def sessions_route(limit: int = 50):
    rows = session_list(limit=limit)
    return {"count": len(rows), "sessions": rows, "lab_db": str(db_path())}


@router.get("/graph")
def graph_route(session_id: str | None = None, limit: int = 200, status: str | None = None):
    data = theorem_graph_view(session_id=session_id, limit=limit)
    if status:
        want = status.strip().lower()
        data["nodes"] = [n for n in data.get("nodes") or [] if str(n.get("status") or "").lower() == want]
        node_ids = {n["id"] for n in data["nodes"]}
        data["edges"] = [
            e for e in data.get("edges") or [] if e.get("src") in node_ids and e.get("dst") in node_ids
        ]
        data["node_count"] = len(data["nodes"])
        data["edge_count"] = len(data["edges"])
        data["filter_status"] = want
    return data


@router.post("/evals")
def evals_route(body: EvalsRequest | None = None):
    started = time.perf_counter()
    payload = {"holdout": True, "try_lake": False}
    if body is not None:
        payload = {"holdout": body.holdout, "try_lake": body.try_lake}
    result = run_agent_evals(payload)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.post("/certificate/verify")
def certificate_verify_route(body: CertificateVerifyRequest):
    started = time.perf_counter()
    try:
        result = verify_certificate_external(
            cert_id=body.cert_id,
            left=body.left,
            right=body.right,
            try_lake=body.try_lake,
            try_lean_lite=body.try_lean_lite,
            timeout_s=body.timeout_s,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"certificate verify failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/discover/preference")
def discover_preference_route(body: PreferenceLoopRequest):
    started = time.perf_counter()
    try:
        result = discovery_preference_pair(
            expr=body.expr,
            query=body.query,
            abstraction=body.abstraction,
            seed=body.seed,
            persist=body.persist,
            export=body.export,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"preference loop failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.get("/preferences")
def preferences_list_route(session_id: str | None = None, limit: int = 100):
    rows = preference_list(session_id=session_id, limit=limit)
    return {"preferences": rows, "count": len(rows), "value": {"count": len(rows)}}


@router.post("/preferences")
def preferences_save_route(body: PreferenceSaveRequest):
    """Persist a human or agent preference pair (local DPO training fuel — free forever)."""
    saved = preference_save(
        {
            "session_id": body.session_id,
            "chosen": body.chosen,
            "rejected": body.rejected,
            "reward_chosen": body.reward_chosen,
            "reward_rejected": body.reward_rejected,
            "payload": {
                "source": body.source,
                "prompt": body.prompt or "Prefer the clearer research brief.",
                "tag": body.tag,
            },
        }
    )
    export = preference_export_jsonl()
    return {
        "ok": True,
        "preference": saved,
        "export": export,
        "value": {"id": saved["id"], "export_count": export.get("count")},
    }


@router.post("/preferences/export")
def preferences_export_route(session_id: str | None = None, limit: int = 5000):
    return preference_export_jsonl(session_id=session_id, limit=limit)


@router.post("/lean/lite")
def lean_lite_route(body: CertificateVerifyRequest):
    if not body.left or not body.right:
        raise HTTPException(400, "left and right required")
    started = time.perf_counter()
    result = run_lean_lite_verify(
        body.left,
        body.right,
        try_lake=body.try_lake,
        timeout_s=body.timeout_s,
    )
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/discover/speak")
async def discover_speak_route(body: DiscoverSpeakRequest):
    """Build a speakable research brief (Underkeel/voice closed loop)."""
    started = time.perf_counter()
    brief = body.brief
    if brief is None:
        loop = discovery_loop(
            expr=body.expr,
            query=body.query,
            abstraction=body.abstraction,
            seed=body.seed,
            invent_count=5,
        )
        brief = loop.get("brief") or {}
        speak = loop.get("speakable") or brief.get("speakable")
    else:
        speak = brief.get("speakable")
        if not speak:
            speak = (
                f"Research brief on {brief.get('expr', 'an expression')}. "
                f"Proven {len(brief.get('proven_identities') or [])}, "
                f"open {len(brief.get('open_conjectures') or [])}."
            )
    text = str(speak)
    source = "local"
    try:
        polished = await underkeel_client.chat(
            text,
            system=(
                "You rewrite a math research brief for spoken voice. "
                "Plain English, 4-8 sentences, no markdown or LaTeX."
            ),
        )
        if polished and polished.strip():
            text = polished.strip()
            source = "underkeel"
    except Exception:  # noqa: BLE001
        pass
    return {
        "op": "discover_speak",
        "text": text,
        "source": source,
        "brief": brief,
        "tag": body.tag,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "value": text,
    }


@router.get("/sota")
def sota_index():
    features = feature_catalog()
    return {
        "count": len(features),
        "features": features,
        "ids": feature_ids(),
        "run": "POST /api/math/sota with {op, payload}",
        "harden": "POST /api/math/sota/harden",
        "batch": "POST /api/math/sota/batch",
    }


@router.post("/sota")
def sota_route(body: SotaRequest):
    started = time.perf_counter()
    try:
        result = run_sota(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"sota failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/sota/batch")
def sota_batch_route(body: SotaBatchRequest):
    if not body.ops:
        raise HTTPException(400, "ops is required")
    results = []
    for item in body.ops:
        started = time.perf_counter()
        try:
            result = run_sota(item.op, item.payload)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
        results.append(
            {
                "tag": item.tag,
                "op": item.op,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "result": result,
            }
        )
    ok = sum(1 for r in results if r["status"] == "ok")
    return {"count": len(results), "ok": ok, "error": len(results) - ok, "results": results}


@router.post("/sota/harden")
def sota_harden_route(body: SotaHardenRequest):
    started = time.perf_counter()
    result = sota_harden({"seeds": body.seeds})
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.get("/rlhf")
def rlhf_index():
    features = rlhf_feature_catalog()
    return {
        "count": len(features),
        "features": features,
        "ids": rlhf_feature_ids(),
        "run": "POST /api/math/rlhf with {op, payload}",
        "harden": "POST /api/math/rlhf/harden",
        "batch": "POST /api/math/rlhf/batch",
    }


@router.post("/rlhf")
def rlhf_route(body: RlhfRequest):
    started = time.perf_counter()
    try:
        result = run_rlhf(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"rlhf failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/rlhf/batch")
def rlhf_batch_route(body: RlhfBatchRequest):
    if not body.ops:
        raise HTTPException(400, "ops is required")
    results = []
    for item in body.ops:
        started = time.perf_counter()
        try:
            result = run_rlhf(item.op, item.payload)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
        results.append(
            {
                "tag": item.tag,
                "op": item.op,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "result": result,
            }
        )
    ok = sum(1 for r in results if r["status"] == "ok")
    return {"count": len(results), "ok": ok, "error": len(results) - ok, "results": results}


@router.post("/rlhf/harden")
def rlhf_harden_route(body: RlhfHardenRequest):
    started = time.perf_counter()
    result = rlhf_harden({"seeds": body.seeds})
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.get("/expanded")
def expanded_index(family: str | None = None):
    features = expanded_feature_catalog()
    if family:
        features = [f for f in features if f["family"] == family]
    families: dict[str, int] = {}
    for feat in expanded_feature_catalog():
        families[feat["family"]] = families.get(feat["family"], 0) + 1
    return {
        "count": len(features),
        "total": len(expanded_feature_ids()),
        "families": families,
        "features": features,
        "ids": [f["id"] for f in features],
        "run": "POST /api/math/expanded with {op, payload}",
        "harden": "POST /api/math/expanded/harden",
        "qa": "POST /api/math/expanded/qa",
        "batch": "POST /api/math/expanded/batch",
    }


@router.post("/expanded")
def expanded_route(body: ExpandedRequest):
    started = time.perf_counter()
    try:
        result = run_expanded(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"expanded failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/expanded/batch")
def expanded_batch_route(body: ExpandedBatchRequest):
    if not body.ops:
        raise HTTPException(400, "ops is required")
    results = []
    for item in body.ops:
        started = time.perf_counter()
        try:
            result = run_expanded(item.op, item.payload)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
        results.append(
            {
                "tag": item.tag,
                "op": item.op,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "result": result,
            }
        )
    ok = sum(1 for r in results if r["status"] == "ok")
    return {"count": len(results), "ok": ok, "error": len(results) - ok, "results": results}


@router.post("/expanded/harden")
def expanded_harden_route(body: ExpandedHardenRequest):
    started = time.perf_counter()
    result = expanded_harden({"limit": body.limit})
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.post("/expanded/qa")
def expanded_qa_route(body: ExpandedHardenRequest):
    started = time.perf_counter()
    result = expanded_qa({"limit": body.limit})
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.get("/frontier")
def frontier_index():
    features = frontier_feature_catalog()
    return {
        "count": len(features),
        "features": features,
        "ids": frontier_feature_ids(),
        "run": "POST /api/math/frontier with {op, payload}",
        "harden": "POST /api/math/frontier/harden",
        "batch": "POST /api/math/frontier/batch",
        "note": (
            "Executable SymPy toys for Geometric Langlands, derived AG/AKSZ TFT, "
            "HoTT, mirror symmetry, modular/automorphic, p-adic/Galois, quantum/cluster."
        ),
    }


@router.post("/frontier")
def frontier_route(body: FrontierRequest):
    started = time.perf_counter()
    try:
        result = run_frontier(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"frontier failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/frontier/batch")
def frontier_batch_route(body: FrontierBatchRequest):
    if not body.ops:
        raise HTTPException(400, "ops is required")
    results = []
    for item in body.ops:
        started = time.perf_counter()
        try:
            result = run_frontier(item.op, item.payload)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
        results.append(
            {
                "tag": item.tag,
                "op": item.op,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "result": result,
            }
        )
    ok = sum(1 for r in results if r["status"] == "ok")
    return {"count": len(results), "ok": ok, "error": len(results) - ok, "results": results}


@router.post("/frontier/harden")
def frontier_harden_route(body: FrontierHardenRequest):
    started = time.perf_counter()
    result = frontier_harden({"seeds": body.seeds})
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if not result.get("ok"):
        raise HTTPException(422, detail=result)
    return result


@router.get("/domains")
def domains():
    catalog = list_domains()
    return {
        "domains": catalog,
        "count": len(catalog),
        "kinds": sum(len(item["kinds"]) for item in catalog),
    }


@router.get("/tools")
def tools():
    catalog = tool_catalog()
    return {"tools": catalog, "count": len(catalog), "agent_tools": tool_names()}


@router.get("/tools/openai")
def tools_openai():
    schemas = openai_tool_schemas()
    return {
        "format": "openai.tools",
        "count": len(schemas),
        "tools": schemas,
        "call": "POST /api/math/tools/call with {name, arguments}",
    }


@router.post("/tools/call")
def tools_call(body: ToolCallRequest):
    started = time.perf_counter()
    try:
        result = dispatch_tool(body.name, body.arguments)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"tool call failed: {exc}") from exc
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


@router.post("/compute")
def compute_route(body: ComputeRequest):
    started = time.perf_counter()
    try:
        result = compute(body.op, body.payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"compute failed: {exc}") from exc
    result["tag"] = body.tag
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    result["provenance"] = {"engine": "sympy", "route": "/api/math/compute"}
    return result


@router.post("/extract")
def extract_route(body: ExtractRequest):
    if body.expr:
        try:
            return extract_expression(body.expr)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    if body.problem:
        return extract_problem(body.problem)
    raise HTTPException(400, "provide expr or problem")


@router.post("/verify")
def verify_route(body: VerifyRequest):
    mode = body.mode.strip().lower()
    try:
        if mode == "equivalence":
            if not body.left or not body.right:
                raise ValueError("left and right are required")
            return verify_equivalence(body.left, body.right)
        if mode == "identity":
            if not body.expr:
                raise ValueError("expr is required")
            return verify_identity(body.expr)
        if mode == "solution":
            if not body.equation or not body.candidate:
                raise ValueError("equation and candidate are required")
            return verify_solution(body.equation, body.symbol or "x", body.candidate)
        raise ValueError("mode must be equivalence|identity|solution")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/create")
def create_route(body: CreateRequest):
    seed = _seed(body.seed)
    try:
        obj = create_object(body.kind, seed=seed, difficulty=body.difficulty, params=body.params)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    obj["provenance"] = {"engine": "voice-studio.math_creator", "route": "/api/math/create"}
    return obj


@router.post("/generate")
def generate(body: GenerateRequest):
    seed = _seed(body.seed)
    try:
        batch = generate_batch(
            domains=body.domains,
            difficulty=body.difficulty,
            seed=seed,
            count=body.count,
            composition_depth=body.composition_depth,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc
    if body.include_extract:
        for problem in batch["problems"]:
            try:
                problem["extract"] = extract_problem(problem)
            except Exception as exc:  # noqa: BLE001 — never fail a corpus on one extract
                problem["extract"] = {"error": str(exc), "kind": problem.get("kind")}
    batch["provenance"] = {
        "engine": "voice-studio.math_creator",
        "route": "/api/math/generate",
        "api_first": True,
    }
    return batch


@router.post("/batch")
def batch_route(body: BatchRequest):
    if not body.ops:
        raise HTTPException(400, "ops is required")
    results = []
    for item in body.ops:
        started = time.perf_counter()
        try:
            result = compute(item.op, item.payload)
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc)}
            status = "error"
        results.append(
            {
                "tag": item.tag,
                "op": item.op,
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "result": result,
            }
        )
    return {"count": len(results), "results": results}


@router.post("/agent")
async def agent_route(body: AgentAskRequest):
    if not body.question.strip():
        raise HTTPException(400, "question is required")
    payload = {"question": body.question, "context": body.context}
    try:
        text = await underkeel_client.chat(
            json.dumps(payload),
            system=_AGENT_SYSTEM,
            model=body.model,
        )
        source = "underkeel"
    except underkeel_client.UnderkeelError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"text": text, "source": source}


@router.post("/lesson")
async def lesson(body: ProblemBody):
    problem = body.problem
    speakable = str(problem.get("speakable") or "").strip()
    if not speakable:
        raise HTTPException(400, "problem.speakable is required")
    payload = {
        "prompt": problem.get("prompt"),
        "answer": problem.get("answer"),
        "steps": [step.get("speak") for step in problem.get("steps") or [] if isinstance(step, dict)],
        "speakable": speakable,
        "extract": extract_problem(problem),
    }
    try:
        text = await underkeel_client.chat(json.dumps(payload), system=_LESSON_SYSTEM)
        source = "underkeel"
    except underkeel_client.UnderkeelError:
        text = speakable
        source = "local"
    return {"text": text, "source": source}


@router.post("/export")
def export_problem(body: ProblemBody):
    problem = body.problem
    if not problem.get("prompt") or not problem.get("answer"):
        raise HTTPException(400, "problem.prompt and problem.answer are required")
    enriched = dict(problem)
    enriched.setdefault("extract", extract_problem(problem))
    pack = write_pack(enriched, settings.outputs_dir)
    pack["url_base"] = f"/media/outputs/math/{pack['id']}"
    pack["extract"] = enriched["extract"]
    return pack


@router.post("/export-batch")
def export_batch(body: BatchBody):
    if not body.problems:
        raise HTTPException(400, "problems is required")
    if len(body.problems) > 64:
        raise HTTPException(400, "at most 64 problems per batch")
    packs = []
    for problem in body.problems:
        if not problem.get("prompt") or not problem.get("answer"):
            raise HTTPException(400, "each problem needs prompt and answer")
        enriched = dict(problem)
        enriched.setdefault("extract", extract_problem(problem))
        pack = write_pack(enriched, settings.outputs_dir)
        pack["url_base"] = f"/media/outputs/math/{pack['id']}"
        packs.append(pack)
    return {"count": len(packs), "packs": packs}


@router.post("/dataset")
def dataset_route(body: DatasetRequest):
    seed = _seed(body.seed)
    try:
        return write_dataset(
            root=settings.outputs_dir,
            domains=body.domains,
            difficulty=body.difficulty,
            seed=seed,
            count=body.count,
            composition_depth=body.composition_depth,
            include_extract=body.include_extract,
            name=body.name,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/packs")
def packs_index(limit: int = 50):
    limit = max(1, min(limit, 200))
    return list_packs(settings.outputs_dir, limit=limit)


@router.get("/packs/{pack_id}")
def packs_get(pack_id: str):
    try:
        return load_pack(settings.outputs_dir, pack_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"pack not found: {pack_id}") from exc


@router.get("/datasets/{dataset_id}")
def datasets_get(dataset_id: str):
    try:
        return load_dataset(settings.outputs_dir, dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"dataset not found: {dataset_id}") from exc
