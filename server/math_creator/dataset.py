from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.math_creator.engine import generate_batch
from server.math_creator.exporting import write_pack
from server.math_creator.extract import extract_problem


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_dataset(
    *,
    root: Path,
    domains: list[str],
    difficulty: int,
    seed: int,
    count: int,
    composition_depth: int,
    include_extract: bool = True,
    name: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    batch = generate_batch(
        domains=domains,
        difficulty=difficulty,
        seed=seed,
        count=count,
        composition_depth=composition_depth,
    )
    if include_extract:
        for problem in batch["problems"]:
            problem["extract"] = extract_problem(problem)

    dataset_id = f"dataset-{seed}-{uuid.uuid4().hex[:8]}"
    folder = root / "math" / "datasets" / dataset_id
    folder.mkdir(parents=True, exist_ok=True)

    packs = []
    for problem in batch["problems"]:
        pack = write_pack(problem, root)
        packs.append(
            {
                "id": pack["id"],
                "dir": pack["dir"],
                "url_base": f"/media/outputs/math/{pack['id']}",
                "domain": problem.get("domain"),
                "kind": problem.get("kind"),
            }
        )

    manifest = {
        "id": dataset_id,
        "name": name or f"math-corpus-{seed}",
        "created_at": _now(),
        "seed": seed,
        "difficulty": difficulty,
        "composition_depth": composition_depth,
        "domains": batch.get("domains") or domains,
        "count": len(batch["problems"]),
        "include_extract": include_extract,
        "problems": batch["problems"],
        "packs": packs,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "provenance": {
            "engine": "voice-studio.math_creator",
            "route": "/api/math/dataset",
            "api_first": True,
        },
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Compact NDJSON stream for agent/dataset loaders.
    with (folder / "problems.ndjson").open("w", encoding="utf-8") as handle:
        for problem in batch["problems"]:
            handle.write(json.dumps(problem, separators=(",", ":")) + "\n")
    return {
        "id": dataset_id,
        "dir": str(folder),
        "url_base": f"/media/outputs/math/datasets/{dataset_id}",
        "files": ["manifest.json", "problems.ndjson"],
        "count": manifest["count"],
        "seed": seed,
        "packs": packs,
        "elapsed_ms": manifest["elapsed_ms"],
    }


def list_packs(root: Path, *, limit: int = 50) -> dict[str, Any]:
    math_root = root / "math"
    packs = []
    if math_root.exists():
        for folder in sorted(math_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not folder.is_dir() or folder.name == "datasets":
                continue
            meta_path = folder / "problem.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
            packs.append(
                {
                    "id": folder.name,
                    "domain": meta.get("domain"),
                    "kind": meta.get("kind"),
                    "seed": meta.get("seed"),
                    "verified": meta.get("verified"),
                    "url_base": f"/media/outputs/math/{folder.name}",
                    "mtime": folder.stat().st_mtime,
                }
            )
            if len(packs) >= limit:
                break
    datasets = []
    dataset_root = math_root / "datasets"
    if dataset_root.exists():
        for folder in sorted(dataset_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            manifest_path = folder / "manifest.json"
            if not manifest_path.exists():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            datasets.append(
                {
                    "id": folder.name,
                    "name": manifest.get("name"),
                    "count": manifest.get("count"),
                    "seed": manifest.get("seed"),
                    "url_base": f"/media/outputs/math/datasets/{folder.name}",
                    "mtime": folder.stat().st_mtime,
                }
            )
            if len(datasets) >= limit:
                break
    return {"packs": packs, "datasets": datasets, "pack_count": len(packs), "dataset_count": len(datasets)}


def load_pack(root: Path, pack_id: str) -> dict[str, Any]:
    folder = root / "math" / pack_id
    path = folder / "problem.json"
    if not path.exists():
        raise FileNotFoundError(pack_id)
    problem = json.loads(path.read_text(encoding="utf-8"))
    return {
        "id": pack_id,
        "dir": str(folder),
        "url_base": f"/media/outputs/math/{pack_id}",
        "problem": problem,
        "files": [p.name for p in folder.iterdir() if p.is_file()],
    }


def load_dataset(root: Path, dataset_id: str) -> dict[str, Any]:
    folder = root / "math" / "datasets" / dataset_id
    path = folder / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(dataset_id)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        "id": dataset_id,
        "dir": str(folder),
        "url_base": f"/media/outputs/math/datasets/{dataset_id}",
        "manifest": manifest,
        "files": [p.name for p in folder.iterdir() if p.is_file()],
    }
