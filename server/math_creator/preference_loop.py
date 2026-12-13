"""Underkeel closed loop: discovery brief → preference pair → RLHF export."""
from __future__ import annotations

from typing import Any

from server.math_creator.discover import discovery_loop
from server.math_creator.lab_store import preference_export_jsonl, preference_save
from server.math_creator.rlhf import run_rlhf


def discovery_preference_pair(
    *,
    expr: str | None = None,
    query: str | None = None,
    abstraction: str = "hard",
    seed: int | None = None,
    persist: bool = True,
    export: bool = True,
) -> dict[str, Any]:
    """Run discovery, build chosen/rejected speakables, score + persist for DPO/Underkeel."""
    loop = discovery_loop(
        expr=expr,
        query=query,
        abstraction=abstraction,
        seed=seed,
        invent_count=6,
    )
    proven = list((loop.get("brief") or {}).get("proven_identities") or [])
    open_c = list((loop.get("brief") or {}).get("open_conjectures") or [])
    refuted = [v for v in (loop.get("verified") or []) if v.get("status") == "refuted"]

    chosen = loop.get("speakable") or (loop.get("brief") or {}).get("speakable") or ""
    if proven:
        chosen = (
            f"Accepted research claim: {loop.get('brief', {}).get('expr')} equals "
            f"{proven[0].get('right')}. Status proven with certificate "
            f"{proven[0].get('certificate_id')}."
        )
    rejected = "Rejected claim: this identity fails under stress testing."
    if refuted:
        rejected = (
            f"Rejected claim: {loop.get('brief', {}).get('expr')} equals "
            f"{refuted[0].get('right')}. Status refuted."
        )
    elif open_c:
        rejected = (
            f"Weaker draft: open conjecture {loop.get('brief', {}).get('expr')} = "
            f"{open_c[0].get('right')} without a certificate."
        )

    # Numeric preference rewards: proven ≻ rejected
    r_w, r_l = 2.0, -1.0
    bt = run_rlhf("bradley_terry", {"r_w": r_w, "r_l": r_l})
    try:
        dpo = run_rlhf(
            "dpo_loss",
            {
                "logp_w": "0",
                "logp_l": "-1",
                "logp_ref_w": "0",
                "logp_ref_l": "0",
                "beta": "0.1",
            },
        )
    except Exception as exc:  # noqa: BLE001
        dpo = {"ok": False, "error": str(exc)}

    pair = {
        "chosen": {"text": chosen, "role": "proven_brief", "reward": r_w},
        "rejected": {"text": rejected, "role": "refuted_or_weak", "reward": r_l},
        "bradley_terry": bt,
        "dpo": dpo,
    }

    saved: dict[str, Any] | None = None
    export_info: dict[str, Any] | None = None
    if persist:
        saved = preference_save(
            {
                "session_id": loop.get("session_id"),
                "chosen": chosen,
                "rejected": rejected,
                "reward_chosen": r_w,
                "reward_rejected": r_l,
                "payload": {
                    "source": "math_creator",
                    "expr": expr,
                    "query": query,
                    "abstraction": abstraction,
                    "prompt": query or f"Research brief for {expr or 'math claim'}",
                    "brief": loop.get("brief"),
                    "loop_value": loop.get("value"),
                    "bradley_terry": bt.get("value"),
                    "dpo": dpo.get("value") if isinstance(dpo, dict) else None,
                },
            }
        )
        if export:
            export_info = preference_export_jsonl(session_id=None)

    return {
        "op": "discovery_preference_pair",
        "ok": True,
        "session_id": loop.get("session_id"),
        "brief": loop.get("brief"),
        "loop_value": loop.get("value"),
        "pair": pair,
        "speakable_chosen": chosen,
        "speakable_rejected": rejected,
        "persisted": saved,
        "export": export_info,
        "value": {
            "session_id": loop.get("session_id"),
            "p_win": bt.get("value"),
            "chosen_chars": len(chosen),
            "rejected_chars": len(rejected),
            "preference_id": (saved or {}).get("id"),
            "export_path": (export_info or {}).get("path"),
            "export_count": (export_info or {}).get("count"),
        },
        "next_actions": [
            {"tool": "math_rlhf", "args": {"op": "bradley_terry", "payload": {"r_w": r_w, "r_l": r_l}}},
            {"tool": "math_discover_speak", "args": {"brief": loop.get("brief")}},
            {"tool": "math_session_get", "args": {"session_id": loop.get("session_id")}},
            {"tool": "math_preference_export", "args": {}},
        ],
        "provenance": {"engine": "voice-studio.math_creator.preference_loop"},
    }
