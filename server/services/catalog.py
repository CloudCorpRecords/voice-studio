from __future__ import annotations

import json
from typing import Any

from server.services import voices as voice_service
from server.services.coach import COACH_SCRIPT, MIN_DURATION

CATEGORIES = [
    {
        "id": "assistant",
        "name": "Assistant",
        "description": "Warm, concise replies for agent talk.",
        "tags": ["assistant", "talk", "fast"],
        "script": COACH_SCRIPT,
    },
    {
        "id": "narration",
        "name": "Narration",
        "description": "Steady long-form reads for stories and docs.",
        "tags": ["narration", "long-form", "quality"],
        "script": (
            "Good evening. Tonight we follow a quiet road through pine and fog, "
            "where every footstep marks a choice you cannot take back. "
            "Listen closely — the details matter when the story turns."
        ),
    },
    {
        "id": "conversational",
        "name": "Conversational",
        "description": "Natural chat tone with clear consonants.",
        "tags": ["conversational", "everyday"],
        "script": (
            "Hey — so the funny thing is, once you hear your own voice back, "
            "you notice every little pause. That's useful. Keep it warm, keep it real, "
            "and don't rush the endings of sentences."
        ),
    },
    {
        "id": "character",
        "name": "Character",
        "description": "Distinct persona for games and stories.",
        "tags": ["character", "persona"],
        "script": (
            "I have waited at the gate longer than the stones remember. "
            "State your purpose clearly, traveler — and do not waste my time "
            "with riddles you cannot finish."
        ),
    },
    {
        "id": "news",
        "name": "News / announce",
        "description": "Crisp, neutral delivery for updates.",
        "tags": ["news", "announce"],
        "script": (
            "Here is your local briefing. First: the studio bake path is faster when "
            "LoRA is skipped. Second: warm both models at startup. Third: catalogue "
            "filters help you find the right clone in seconds."
        ),
    },
]


def preset_templates() -> list[dict[str, Any]]:
    return [
        {
            **cat,
            "targets": {
                "min_refs": 2,
                "min_duration_s": MIN_DURATION,
                "ideal_duration_s": 18.0,
            },
        }
        for cat in CATEGORIES
    ]


def _haystack(meta: dict[str, Any]) -> str:
    parts = [
        meta.get("name") or "",
        meta.get("language") or "",
        meta.get("category") or "",
        meta.get("description") or "",
        " ".join(meta.get("tags") or []),
        meta.get("ref_text") or "",
    ]
    return " ".join(parts).lower()


def catalog_voices(
    *,
    q: str | None = None,
    tag: str | None = None,
    category: str | None = None,
    ready: bool | None = None,
    baked: bool | None = None,
    sort: str = "updated",
) -> dict[str, Any]:
    rows = voice_service.list_voices()
    query = (q or "").strip().lower()
    tag_l = (tag or "").strip().lower()
    cat_l = (category or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    for row in rows:
        if query and query not in _haystack(row):
            continue
        tags = [str(t).lower() for t in (row.get("tags") or [])]
        if tag_l and tag_l not in tags:
            continue
        if cat_l and str(row.get("category") or "").lower() != cat_l:
            continue
        is_ready = bool(row.get("human_like_ready"))
        if ready is not None and is_ready != ready:
            continue
        is_baked = bool(row.get("bake"))
        if baked is not None and is_baked != baked:
            continue
        filtered.append(row)

    if sort == "name":
        filtered.sort(key=lambda v: (v.get("name") or "").lower())
    elif sort == "duration":
        filtered.sort(
            key=lambda v: float((v.get("audio") or {}).get("duration_s") or 0.0),
            reverse=True,
        )
    elif sort == "ready":
        filtered.sort(
            key=lambda v: (not bool(v.get("human_like_ready")), (v.get("name") or "").lower())
        )
    else:
        filtered.sort(key=lambda v: str(v.get("updated_at") or ""), reverse=True)

    all_tags: set[str] = set()
    all_cats: set[str] = set()
    for row in rows:
        for t in row.get("tags") or []:
            all_tags.add(str(t))
        if row.get("category"):
            all_cats.add(str(row["category"]))

    return {
        "voices": filtered,
        "count": len(filtered),
        "total": len(rows),
        "facets": {
            "tags": sorted(all_tags),
            "categories": sorted(all_cats) or [c["id"] for c in CATEGORIES],
            "ready": sum(1 for v in rows if v.get("human_like_ready")),
            "baked": sum(1 for v in rows if v.get("bake")),
        },
        "presets": preset_templates(),
    }


def seed_catalog_metadata() -> dict[str, Any]:
    """Enrich existing voices with category/tags/description for a usable catalogue."""
    seeds = [
        {
            "match": ("clean", "demo"),
            "category": "assistant",
            "tags": ["assistant", "demo", "talk"],
            "description": "Starter assistant clone — add a second 12–20s take, then Bake.",
        },
        {
            "match": ("demo", "voice"),
            "category": "conversational",
            "tags": ["conversational", "demo"],
            "description": "Starter conversational clone for everyday lines.",
        },
    ]
    updated: list[str] = []
    for voice in voice_service.list_voices():
        name = (voice.get("name") or "").lower()
        for seed in seeds:
            if not all(tok in name for tok in seed["match"]):
                continue
            fields: dict[str, Any] = {
                "category": seed["category"],
                "description": seed["description"],
                "tags": list(seed["tags"]),
            }
            voice_service.update_voice(voice["id"], **fields)
            updated.append(voice["id"])
            break
    return {"ok": True, "updated": updated, "presets": preset_templates()}


def apply_preset_to_voice(voice_id: str, preset_id: str) -> dict[str, Any]:
    preset = next((p for p in CATEGORIES if p["id"] == preset_id), None)
    if not preset:
        raise KeyError(preset_id)
    meta = voice_service.get_voice(voice_id)
    tags = list(dict.fromkeys([*(meta.get("tags") or []), *preset["tags"]]))
    return voice_service.update_voice(
        voice_id,
        tags=tags,
        category=preset["id"],
        description=preset["description"],
        # ref_text only if empty — don't clobber a real transcript
        **({} if (meta.get("ref_text") or "").strip() else {"ref_text": preset["script"]}),
    )
