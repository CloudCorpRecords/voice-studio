"""Durable Math Creator lab store: sessions, theorem graph, certificates (SQLite)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from server.config import settings

_LOCK = threading.RLock()
_DB_PATH = settings.math_lab_dir / "lab.sqlite3"


def _connect() -> sqlite3.Connection:
    settings.math_lab_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _init(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            goal TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS graph_nodes (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            kind TEXT NOT NULL,
            label TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS graph_edges (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            relation TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY(src) REFERENCES graph_nodes(id) ON DELETE CASCADE,
            FOREIGN KEY(dst) REFERENCES graph_nodes(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS certificates (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            claim_left TEXT NOT NULL,
            claim_right TEXT NOT NULL,
            status TEXT NOT NULL,
            methods_json TEXT NOT NULL,
            artifact_json TEXT NOT NULL,
            lean_stub TEXT,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS preference_pairs (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            chosen TEXT NOT NULL,
            rejected TEXT NOT NULL,
            reward_chosen REAL NOT NULL,
            reward_rejected REAL NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_nodes_session ON graph_nodes(session_id);
        CREATE INDEX IF NOT EXISTS idx_edges_session ON graph_edges(session_id);
        CREATE INDEX IF NOT EXISTS idx_certs_session ON certificates(session_id);
        CREATE INDEX IF NOT EXISTS idx_prefs_session ON preference_pairs(session_id);
        CREATE INDEX IF NOT EXISTS idx_prefs_created ON preference_pairs(created_at);
        """
    )
    conn.commit()


def db_path() -> Path:
    return _DB_PATH


def ensure_db() -> Path:
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
        finally:
            conn.close()
    return _DB_PATH


def _now() -> float:
    return time.time()


def _jid() -> str:
    return uuid.uuid4().hex[:12]


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


def _loads(text: str) -> Any:
    return json.loads(text or "{}")


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def session_save(session: dict[str, Any]) -> dict[str, Any]:
    ensure_db()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            conn.execute(
                """
                INSERT INTO sessions(id, title, goal, created_at, updated_at, payload_json)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  title=excluded.title,
                  goal=excluded.goal,
                  updated_at=excluded.updated_at,
                  payload_json=excluded.payload_json
                """,
                (
                    session["id"],
                    session.get("title") or session["id"],
                    session.get("goal") or "",
                    float(session.get("created_at") or _now()),
                    float(session.get("updated_at") or _now()),
                    _dumps(session),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return session


def session_load(session_id: str) -> dict[str, Any] | None:
    ensure_db()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            row = conn.execute("SELECT payload_json FROM sessions WHERE id=?", (session_id,)).fetchone()
            if not row:
                return None
            return dict(_loads(row["payload_json"]))
        finally:
            conn.close()


def session_list(limit: int = 50) -> list[dict[str, Any]]:
    ensure_db()
    limit = max(1, min(int(limit), 200))
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            rows = conn.execute(
                "SELECT id, title, goal, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def session_delete(session_id: str) -> bool:
    ensure_db()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            cur = conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Theorem graph
# ---------------------------------------------------------------------------


def graph_add_node(
    *,
    kind: str,
    label: str,
    status: str = "open",
    session_id: str | None = None,
    payload: dict[str, Any] | None = None,
    node_id: str | None = None,
) -> dict[str, Any]:
    ensure_db()
    nid = node_id or _jid()
    created = _now()
    body = {
        "id": nid,
        "session_id": session_id,
        "kind": kind,
        "label": label,
        "status": status,
        "payload": payload or {},
        "created_at": created,
    }
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            conn.execute(
                """
                INSERT INTO graph_nodes(id, session_id, kind, label, status, payload_json, created_at)
                VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  kind=excluded.kind,
                  label=excluded.label,
                  status=excluded.status,
                  payload_json=excluded.payload_json
                """,
                (nid, session_id, kind, label, status, _dumps(payload or {}), created),
            )
            conn.commit()
        finally:
            conn.close()
    return body


def graph_add_edge(
    *,
    src: str,
    dst: str,
    relation: str,
    session_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_db()
    eid = _jid()
    created = _now()
    body = {
        "id": eid,
        "session_id": session_id,
        "src": src,
        "dst": dst,
        "relation": relation,
        "payload": payload or {},
        "created_at": created,
    }
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            conn.execute(
                """
                INSERT INTO graph_edges(id, session_id, src, dst, relation, payload_json, created_at)
                VALUES(?,?,?,?,?,?,?)
                """,
                (eid, session_id, src, dst, relation, _dumps(payload or {}), created),
            )
            conn.commit()
        finally:
            conn.close()
    return body


def graph_get(session_id: str | None = None, limit: int = 200) -> dict[str, Any]:
    ensure_db()
    limit = max(1, min(int(limit), 1000))
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            if session_id:
                nodes = conn.execute(
                    "SELECT * FROM graph_nodes WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
                edges = conn.execute(
                    "SELECT * FROM graph_edges WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                nodes = conn.execute(
                    "SELECT * FROM graph_nodes ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                edges = conn.execute(
                    "SELECT * FROM graph_edges ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            node_rows = []
            for r in nodes:
                item = dict(r)
                item["payload"] = _loads(item.pop("payload_json"))
                node_rows.append(item)
            edge_rows = []
            for r in edges:
                item = dict(r)
                item["payload"] = _loads(item.pop("payload_json"))
                edge_rows.append(item)
            return {
                "session_id": session_id,
                "nodes": node_rows,
                "edges": edge_rows,
                "node_count": len(node_rows),
                "edge_count": len(edge_rows),
                "value": {"nodes": len(node_rows), "edges": len(edge_rows)},
            }
        finally:
            conn.close()


def graph_update_node_status(node_id: str, status: str) -> dict[str, Any]:
    ensure_db()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            row = conn.execute("SELECT * FROM graph_nodes WHERE id=?", (node_id,)).fetchone()
            if not row:
                raise ValueError(f"unknown graph node {node_id}")
            payload = _loads(row["payload_json"])
            conn.execute("UPDATE graph_nodes SET status=? WHERE id=?", (status, node_id))
            conn.commit()
            return {
                "id": node_id,
                "status": status,
                "kind": row["kind"],
                "label": row["label"],
                "payload": payload,
            }
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Certificates
# ---------------------------------------------------------------------------


def certificate_save(cert: dict[str, Any]) -> dict[str, Any]:
    ensure_db()
    cid = cert.get("id") or _jid()
    created = float(cert.get("created_at") or _now())
    cert = dict(cert)
    cert["id"] = cid
    cert["created_at"] = created
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            conn.execute(
                """
                INSERT INTO certificates(
                  id, session_id, claim_left, claim_right, status, methods_json, artifact_json, lean_stub, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  status=excluded.status,
                  methods_json=excluded.methods_json,
                  artifact_json=excluded.artifact_json,
                  lean_stub=excluded.lean_stub
                """,
                (
                    cid,
                    cert.get("session_id"),
                    cert.get("claim_left") or cert.get("left") or "",
                    cert.get("claim_right") or cert.get("right") or "",
                    cert.get("status") or "unknown",
                    _dumps(cert.get("methods") or []),
                    _dumps(cert.get("artifact") or cert),
                    cert.get("lean_stub"),
                    created,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    # also write JSON artifact for agents
    out = settings.math_lab_dir / "certs" / f"{cid}.json"
    out.write_text(_dumps(cert), encoding="utf-8")
    cert["path"] = str(out)
    return cert


def certificate_get(cert_id: str) -> dict[str, Any] | None:
    ensure_db()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            row = conn.execute("SELECT * FROM certificates WHERE id=?", (cert_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["methods"] = _loads(item.pop("methods_json"))
            item["artifact"] = _loads(item.pop("artifact_json"))
            return item
        finally:
            conn.close()


def certificate_list(
    session_id: str | None = None,
    limit: int = 50,
    *,
    q: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    ensure_db()
    limit = max(1, min(int(limit), 200))
    needle = (q or "").strip().lower()
    want_status = (status or "").strip().lower()
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            clauses: list[str] = []
            params: list[Any] = []
            if session_id:
                clauses.append("session_id=?")
                params.append(session_id)
            if want_status and want_status != "all":
                clauses.append("lower(status)=?")
                params.append(want_status)
            if needle:
                clauses.append(
                    "(lower(id) LIKE ? OR lower(ifnull(claim_left,'')) LIKE ? "
                    "OR lower(ifnull(claim_right,'')) LIKE ? OR lower(ifnull(status,'')) LIKE ?)"
                )
                like = f"%{needle}%"
                params.extend([like, like, like, like])
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT id, session_id, claim_left, claim_right, status, created_at "
                f"FROM certificates {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Preference pairs (DPO / Underkeel training export)
# ---------------------------------------------------------------------------


def preference_save(pair: dict[str, Any]) -> dict[str, Any]:
    """Persist a chosen/rejected speakable pair for RLHF/DPO training."""
    ensure_db()
    pid = pair.get("id") or _jid()
    created = float(pair.get("created_at") or _now())
    body = {
        "id": pid,
        "session_id": pair.get("session_id"),
        "chosen": str(pair.get("chosen") or ""),
        "rejected": str(pair.get("rejected") or ""),
        "reward_chosen": float(pair.get("reward_chosen", 2.0)),
        "reward_rejected": float(pair.get("reward_rejected", -1.0)),
        "payload": pair.get("payload") or {},
        "created_at": created,
        "source": pair.get("source") or "math_creator",
    }
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            conn.execute(
                """
                INSERT INTO preference_pairs(
                  id, session_id, chosen, rejected, reward_chosen, reward_rejected, payload_json, created_at
                ) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  chosen=excluded.chosen,
                  rejected=excluded.rejected,
                  reward_chosen=excluded.reward_chosen,
                  reward_rejected=excluded.reward_rejected,
                  payload_json=excluded.payload_json
                """,
                (
                    pid,
                    body["session_id"],
                    body["chosen"],
                    body["rejected"],
                    body["reward_chosen"],
                    body["reward_rejected"],
                    _dumps({**body["payload"], "source": body["source"]}),
                    created,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return body


def preference_list(session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    ensure_db()
    limit = max(1, min(int(limit), 500))
    with _LOCK:
        conn = _connect()
        try:
            _init(conn)
            if session_id:
                rows = conn.execute(
                    "SELECT * FROM preference_pairs WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM preference_pairs ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["payload"] = _loads(item.pop("payload_json"))
                out.append(item)
            return out
        finally:
            conn.close()


def preference_export_jsonl(
    *,
    path: Path | None = None,
    session_id: str | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """Write DPO-style JSONL + Underkeel chat-turn pack (local, free forever)."""
    rows = preference_list(session_id=session_id, limit=limit)
    export_dir = settings.math_lab_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = path or (export_dir / "preferences.jsonl")
    underkeel_path = export_dir / "underkeel_prefs.jsonl"
    lines: list[str] = []
    underkeel_lines: list[str] = []
    for row in reversed(rows):  # chronological
        prompt = (
            (row.get("payload") or {}).get("prompt")
            or (row.get("payload") or {}).get("query")
            or "Prefer the mathematically sound research brief."
        )
        record = {
            "id": row["id"],
            "session_id": row.get("session_id"),
            "chosen": row["chosen"],
            "rejected": row["rejected"],
            "prompt": prompt,
            "rewards": {
                "chosen": row["reward_chosen"],
                "rejected": row["reward_rejected"],
            },
            "source": (row.get("payload") or {}).get("source") or "math_creator",
            "created_at": row["created_at"],
            "meta": row.get("payload") or {},
        }
        lines.append(_dumps(record))
        # Chat-turn pack Underkeel / llama.cpp fine-tunes can ingest offline.
        underkeel_lines.append(
            _dumps(
                {
                    "id": row["id"],
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are Voice Studio Math Creator. Prefer exact, certified research briefs.",
                        },
                        {"role": "user", "content": str(prompt)},
                        {"role": "assistant", "content": row["chosen"]},
                    ],
                    "rejected": row["rejected"],
                    "source": "math_lab_local",
                }
            )
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    underkeel_path.write_text(
        "\n".join(underkeel_lines) + ("\n" if underkeel_lines else ""),
        encoding="utf-8",
    )
    return {
        "path": str(out_path),
        "underkeel_path": str(underkeel_path),
        "count": len(lines),
        "value": {
            "path": str(out_path),
            "underkeel_path": str(underkeel_path),
            "count": len(lines),
        },
    }


def certificate_export_jsonl(
    *,
    path: Path | None = None,
    session_id: str | None = None,
    limit: int = 2000,
) -> dict[str, Any]:
    """Export certificate summaries for offline archives / sharing."""
    rows = certificate_list(session_id=session_id, limit=limit)
    export_dir = settings.math_lab_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = path or (export_dir / "certificates.jsonl")
    lines: list[str] = []
    for row in reversed(rows):
        full = certificate_get(str(row["id"])) or row
        lines.append(
            _dumps(
                {
                    "id": full.get("id"),
                    "session_id": full.get("session_id"),
                    "status": full.get("status"),
                    "claim_left": full.get("claim_left"),
                    "claim_right": full.get("claim_right"),
                    "lean_stub": full.get("lean_stub"),
                    "created_at": full.get("created_at"),
                }
            )
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "path": str(out_path),
        "count": len(lines),
        "value": {"path": str(out_path), "count": len(lines)},
    }


ensure_db()
