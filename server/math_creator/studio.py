"""Atelier studio dashboard snapshot (API + MCP)."""
from __future__ import annotations

from typing import Any

from server.math_creator.discover import discovery_loop
from server.math_creator.lab_store import (
    certificate_export_jsonl,
    certificate_get,
    certificate_list,
    db_path,
    preference_export_jsonl,
    preference_list,
    session_list,
)
from server.math_creator.lean_check import lean_toolchain_available, run_lean_lite_verify
from server.math_creator.proof_lab import issue_certificate
from server.services import underkeel_client

STUDIO_VERSION = "1.8.0"

# Curated journeys: one-tap seed → discover ritual.
JOURNEYS: list[dict[str, str]] = [
    {
        "id": "square",
        "label": "Square",
        "expr": "(x+1)**2",
        "query": "expand square",
        "right": "x**2+2*x+1",
        "abstraction": "soft",
    },
    {
        "id": "difference",
        "label": "Difference",
        "expr": "(x-1)*(x+1)",
        "query": "difference of squares",
        "right": "x**2-1",
        "abstraction": "soft",
    },
    {
        "id": "trig1",
        "label": "Trig 1",
        "expr": "sin(x)**2+cos(x)**2",
        "query": "pythagoras",
        "right": "1",
        "abstraction": "medium",
    },
    {
        "id": "cube",
        "label": "Cube",
        "expr": "x**3-1",
        "query": "factor cube",
        "right": "(x-1)*(x**2+x+1)",
        "abstraction": "hard",
    },
    {
        "id": "exp",
        "label": "Exp cancel",
        "expr": "exp(x)*exp(-x)",
        "query": "exponential identity",
        "right": "1",
        "abstraction": "hard",
    },
    {
        "id": "log",
        "label": "Log sum",
        "expr": "log(x)+log(y)",
        "query": "log product",
        "right": "log(x*y)",
        "abstraction": "medium",
    },
]


async def studio_snapshot() -> dict[str, Any]:
    prefs = preference_list(limit=500)
    certs = certificate_list(limit=200)
    sessions = session_list(limit=20)
    export = preference_export_jsonl()
    cert_export = certificate_export_jsonl(limit=500)
    underkeel = await underkeel_client.health()
    recent_prefs = [
        {
            "id": p.get("id"),
            "chosen": (str(p.get("chosen") or ""))[:160],
            "rejected": (str(p.get("rejected") or ""))[:120],
            "created_at": p.get("created_at"),
        }
        for p in prefs[:6]
    ]
    return {
        "ok": True,
        "version": STUDIO_VERSION,
        "lab_db": str(db_path()),
        "studio_url": "/studio",
        "certificates": len(certs),
        "preferences": len(prefs),
        "sessions": len(sessions),
        "recent_sessions": sessions[:8],
        "recent_certificates": certs[:12],
        "recent_preferences": recent_prefs,
        "journeys": JOURNEYS,
        "lean": lean_toolchain_available(),
        "underkeel": underkeel,
        "exports": {
            "preferences": export.get("path"),
            "underkeel_prefs": export.get("underkeel_path"),
            "certificates": cert_export.get("path"),
            "count": export.get("count"),
            "certificate_count": cert_export.get("count"),
        },
        "value": {
            "certificates": len(certs),
            "preferences": len(prefs),
            "underkeel_ok": bool(underkeel.get("ok")),
            "studio_url": "/studio",
            "journeys": len(JOURNEYS),
        },
    }


def journey_by_id(journey_id: str) -> dict[str, str] | None:
    needle = (journey_id or "").strip().lower()
    if not needle:
        return None
    for item in JOURNEYS:
        if item["id"] == needle or item["label"].lower() == needle:
            return item
    return None


def run_journey(
    journey_id: str = "",
    *,
    certify: bool = True,
    lean_lite: bool = True,
    invent_count: int = 6,
    seed: int | None = None,
) -> dict[str, Any]:
    """One-shot curated atelier journey: discover → optional seal → lean_lite."""
    journey = journey_by_id(journey_id) or (JOURNEYS[0] if not journey_id.strip() else None)
    if not journey:
        known = [j["id"] for j in JOURNEYS]
        raise ValueError(f"unknown journey {journey_id!r}; choose one of {known}")

    loop = discovery_loop(
        expr=journey["expr"],
        query=journey["query"],
        abstraction=journey.get("abstraction") or "hard",
        seed=seed,
        invent_count=invent_count,
    )
    verified = list(loop.get("verified") or [])
    proven = next((v for v in verified if v.get("status") == "proven"), None)
    right = str((proven or {}).get("right") or journey.get("right") or "")
    cert: dict[str, Any] | None = None
    lean: dict[str, Any] | None = None
    if certify and right:
        cert = issue_certificate(
            journey["expr"],
            right,
            session_id=loop.get("session_id"),
            seed=seed,
            samples=16,
            persist=True,
        )
        if lean_lite and cert:
            lean = run_lean_lite_verify(
                journey["expr"],
                right,
                status=str(cert.get("status") or ""),
                try_lake=False,
            )
    return {
        "ok": True,
        "journey": journey,
        "loop": loop,
        "certificate": cert,
        "lean_lite": lean,
        "session_id": loop.get("session_id"),
        "value": {
            "journey_id": journey["id"],
            "expr": journey["expr"],
            "right": right,
            "cert_id": (cert or {}).get("id"),
            "status": (cert or {}).get("status") or (proven or {}).get("status"),
        },
        "next_actions": [
            {"tool": "math_certificate_verify", "args": {"cert_id": (cert or {}).get("id")}},
            {"tool": "math_preference_loop", "args": {"expr": journey["expr"], "query": journey["query"]}},
            {"tool": "math_studio", "args": {}},
        ],
    }


def replay_certificate(cert_id: str) -> dict[str, Any]:
    """Load a sealed certificate back into ritual-shaped fields."""
    cert = certificate_get(cert_id)
    if not cert:
        raise ValueError(f"unknown certificate {cert_id}")
    left = str(cert.get("claim_left") or "")
    right = str(cert.get("claim_right") or "")
    return {
        "ok": True,
        "certificate": cert,
        "ritual": {
            "expr": left,
            "right": right,
            "query": f"replay {cert_id}",
            "session_id": cert.get("session_id"),
            "status": cert.get("status"),
        },
        "value": {"cert_id": cert_id, "expr": left, "right": right},
    }


def run_journeys(
    journey_ids: list[str] | None = None,
    *,
    certify: bool = True,
    lean_lite: bool = False,
    invent_count: int = 4,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run several curated journeys; lean_lite off by default for speed."""
    ids = [str(j).strip() for j in (journey_ids or []) if str(j).strip()]
    if not ids:
        ids = [j["id"] for j in JOURNEYS]
    results: list[dict[str, Any]] = []
    for i, jid in enumerate(ids):
        trip_seed = (seed + i) if seed is not None else None
        try:
            trip = run_journey(
                jid,
                certify=certify,
                lean_lite=lean_lite,
                invent_count=invent_count,
                seed=trip_seed,
            )
            results.append(
                {
                    "ok": True,
                    "journey_id": trip["journey"]["id"],
                    "status": (trip.get("value") or {}).get("status"),
                    "cert_id": (trip.get("value") or {}).get("cert_id"),
                }
            )
        except ValueError as exc:
            results.append({"ok": False, "journey_id": jid, "error": str(exc)})
    proven = sum(1 for r in results if r.get("status") == "proven")
    return {
        "ok": all(r.get("ok") for r in results),
        "count": len(results),
        "proven": proven,
        "results": results,
        "value": {"count": len(results), "proven": proven},
        "next_actions": [{"tool": "math_studio", "args": {}}, {"tool": "math_certificate_export", "args": {}}],
    }
