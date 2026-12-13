"""500-feature expanded math catalog (classical + ML + pref extras)."""
from __future__ import annotations

from typing import Any

import sympy as sp

from server.math_creator.expanded_build import build_features, _s

_FEATURES, _HANDLERS = build_features()


def feature_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": f["id"],
            "n": f["n"],
            "family": f["family"],
            "title": f["title"],
            "formula": f["formula"],
            "question": f["question"],
            "uses": list(f["uses"]),
        }
        for f in _FEATURES
    ]


def feature_ids() -> list[str]:
    return [f["id"] for f in _FEATURES]


def feature_by_id(feature_id: str) -> dict[str, Any]:
    for feat in _FEATURES:
        if feat["id"] == feature_id:
            return feat
    raise KeyError(feature_id)


def expanded_tool_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": f["id"],
            "group": "expanded",
            "summary": f"{f['title']} — {f['formula']}",
            "family": f["family"],
            "n": f["n"],
        }
        for f in _FEATURES
    ]


def run_expanded(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    name = (op or "").strip()
    if name not in _HANDLERS:
        # allow bare slug if unique
        matches = [fid for fid in _HANDLERS if fid.endswith("__" + name) or fid == name]
        if len(matches) == 1:
            name = matches[0]
        else:
            raise ValueError(f"unknown expanded op {op}")
    feat = feature_by_id(name)
    body = dict(feat["default_payload"])
    body.update(dict(payload or {}))
    value = _HANDLERS[name](body)
    rendered = value if isinstance(value, (list, dict, bool, str, int)) else _s(value)
    return {
        "op": name,
        "family": feat["family"],
        "title": feat["title"],
        "formula": feat["formula"],
        "question": feat["question"],
        "payload": body,
        "expected_default": feat["expected"],
        "value": rendered,
        "provenance": {"engine": "voice-studio.math_creator.expanded", "feature": name},
    }


def expanded_harden(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run every feature's default fixture and check exact expected answer."""
    payload = payload or {}
    limit = payload.get("limit")
    features = _FEATURES if limit is None else _FEATURES[: int(limit)]
    checks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for feat in features:
        fid = feat["id"]
        try:
            got = _HANDLERS[fid](dict(feat["default_payload"]))
            exp = feat["expected"]
            if isinstance(exp, (list, dict, bool)):
                ok = got == exp
            else:
                ok = sp.simplify(sp.sympify(got) - sp.sympify(exp)) == 0
            entry = {"name": fid, "ok": bool(ok), "got": _s(got) if not isinstance(got, (list, dict, bool, str, int)) else got, "expected": exp}
        except Exception as exc:  # noqa: BLE001
            entry = {"name": fid, "ok": False, "error": str(exc)}
            ok = False
        checks.append(entry)
        if not entry["ok"]:
            failures.append(entry)
    passed = sum(1 for c in checks if c["ok"])
    return {
        "op": "expanded_harden",
        "passed": passed,
        "failed": len(failures),
        "total": len(checks),
        "ok": len(failures) == 0,
        "failures": failures[:50],
        "value": {"passed": passed, "failed": len(failures), "ok": len(failures) == 0},
    }


def expanded_qa(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Q/A every feature: ask the registered question, check default answer."""
    payload = payload or {}
    limit = payload.get("limit")
    features = _FEATURES if limit is None else _FEATURES[: int(limit)]
    results = []
    for feat in features:
        try:
            out = run_expanded(feat["id"], {})
            got = out["value"]
            exp = feat["expected"]
            if isinstance(exp, (list, dict, bool)):
                ok = got == exp
            else:
                ok = sp.simplify(sp.sympify(got) - sp.sympify(exp)) == 0
            results.append(
                {
                    "id": feat["id"],
                    "family": feat["family"],
                    "q": feat["question"],
                    "got": got,
                    "expected": exp,
                    "status": "PASS" if ok else "FAIL",
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "id": feat["id"],
                    "family": feat["family"],
                    "q": feat["question"],
                    "got": str(exc),
                    "expected": feat["expected"],
                    "status": "FAIL",
                }
            )
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = [r for r in results if r["status"] == "FAIL"]
    return {
        "op": "expanded_qa",
        "total": len(results),
        "pass": passed,
        "fail": len(failed),
        "ok": len(failed) == 0,
        "failures": failed[:50],
        "results": results,
        "value": {"pass": passed, "fail": len(failed), "ok": len(failed) == 0},
    }
