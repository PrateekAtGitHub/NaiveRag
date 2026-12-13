"""SQLite-backed document registry and ingestion job log.

The registry is the source of truth for *what is indexed*: it enables
incremental re-indexing (skip unchanged content hashes), deletions that cascade
to the vector/sparse indexes, auditability, and job status for async ingestion.
Swap for Postgres in multi-replica deployments (same schema).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from rag.models import utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT,
    content_hash TEXT NOT NULL,
    acl_groups TEXT NOT NULL,
    metadata TEXT NOT NULL,
    chunk_ids TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    indexed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_documents_tenant ON documents(tenant_id);
CREATE INDEX IF NOT EXISTS ix_documents_hash ON documents(tenant_id, content_hash);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL,
    stats TEXT NOT NULL,
    errors TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    rating INTEGER NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS query_log (
    request_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    query TEXT NOT NULL,
    answer TEXT,
    chunk_ids TEXT,
    grounded INTEGER,
    latency_ms TEXT,
    created_at TEXT NOT NULL
);
"""


class Registry:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ---- documents ---------------------------------------------------------
    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return self._doc_row(row) if row else None

    def find_by_hash(self, tenant_id: str, content_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE tenant_id=? AND content_hash=?", (tenant_id, content_hash)
            ).fetchone()
        return self._doc_row(row) if row else None

    def upsert_document(
        self, *, doc_id, tenant_id, source, title, content_hash, acl_groups, metadata, chunk_ids
    ) -> int:
        existing = self.get_document(doc_id)
        version = (existing["version"] + 1) if existing else 1
        with self.tx() as c:
            c.execute(
                """INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(doc_id) DO UPDATE SET source=excluded.source, title=excluded.title,
                content_hash=excluded.content_hash, acl_groups=excluded.acl_groups,
                metadata=excluded.metadata, chunk_ids=excluded.chunk_ids,
                version=excluded.version, indexed_at=excluded.indexed_at""",
                (
                    doc_id, tenant_id, source, title, content_hash, json.dumps(acl_groups),
                    json.dumps(metadata, default=str), json.dumps(chunk_ids), version, utcnow().isoformat(),
                ),
            )
        return version

    def delete_document(self, doc_id: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def list_documents(self, tenant_id: str, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE tenant_id=? ORDER BY indexed_at DESC LIMIT ? OFFSET ?",
                (tenant_id, limit, offset),
            ).fetchall()
        return [self._doc_row(r) for r in rows]

    def sources_for_tenant(self, tenant_id: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT source, doc_id FROM documents WHERE tenant_id=?", (tenant_id,)
            ).fetchall()
        return {r["source"]: r["doc_id"] for r in rows}

    def stats(self) -> dict[str, int]:
        with self._lock:
            n_docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            n_jobs = self._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        return {"documents": n_docs, "jobs": n_jobs}

    def version(self) -> str:
        """Changes whenever documents are added, updated or deleted."""
        with self._lock:
            n, last = self._conn.execute("SELECT COUNT(*), MAX(indexed_at) FROM documents").fetchone()
        return f"{n}:{last}"

    @staticmethod
    def _doc_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for k in ("acl_groups", "metadata", "chunk_ids"):
            d[k] = json.loads(d[k])
        return d

    # ---- jobs --------------------------------------------------------------
    def create_job(self, tenant_id: str) -> str:
        job_id = uuid.uuid4().hex
        now = utcnow().isoformat()
        with self.tx() as c:
            c.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",
                (job_id, tenant_id, "queued", "{}", "[]", now, now),
            )
        return job_id

    def update_job(self, job_id: str, status: str, stats: dict | None = None, errors: list | None = None):
        with self.tx() as c:
            c.execute(
                "UPDATE jobs SET status=?, stats=COALESCE(?, stats), errors=COALESCE(?, errors), updated_at=? WHERE job_id=?",
                (
                    status,
                    json.dumps(stats) if stats is not None else None,
                    json.dumps(errors) if errors is not None else None,
                    utcnow().isoformat(),
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["stats"], d["errors"] = json.loads(d["stats"]), json.loads(d["errors"])
        return d

    # ---- feedback / query log ---------------------------------------------
    def log_query(self, request_id, tenant_id, query, answer, chunk_ids, grounded, latency_ms):
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO query_log VALUES (?,?,?,?,?,?,?,?)",
                (
                    request_id, tenant_id, query, answer, json.dumps(chunk_ids), int(grounded),
                    json.dumps(latency_ms), utcnow().isoformat(),
                ),
            )

    def add_feedback(self, request_id: str, tenant_id: str, rating: int, comment: str | None):
        with self.tx() as c:
            c.execute(
                "INSERT INTO feedback (request_id, tenant_id, rating, comment, created_at) VALUES (?,?,?,?,?)",
                (request_id, tenant_id, rating, comment, utcnow().isoformat()),
            )

    def query_exists(self, request_id: str, tenant_id: str) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    "SELECT 1 FROM query_log WHERE request_id=? AND tenant_id=?", (request_id, tenant_id)
                ).fetchone()
                is not None
            )
