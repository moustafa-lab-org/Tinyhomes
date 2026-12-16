"""Local state in one SQLite file: QC results, gate decisions, human overrides, result cache.

Assemblies are identified by the SHA-256 of the FASTA file, so a pass belongs to exactly
the file that was checked. Editing or replacing the file invalidates it.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS qc (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sha256 TEXT NOT NULL, created REAL NOT NULL,
    path TEXT, species TEXT, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS qc_sha ON qc(sha256);
CREATE TABLE IF NOT EXISTS gate (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sha256 TEXT NOT NULL, created REAL NOT NULL,
    session TEXT, decision TEXT NOT NULL, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS gate_sha ON gate(sha256);
CREATE TABLE IF NOT EXISTS override (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sha256 TEXT NOT NULL, created REAL NOT NULL,
    decision TEXT NOT NULL, who TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS override_sha ON override(sha256);
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY, kind TEXT, created REAL NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS job_index (
    job_id TEXT PRIMARY KEY, key TEXT, kind TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS job_key ON job_index(key);
"""
OVERRIDE_CLEAR = "clear"   # an override row with this decision withdraws the override before it


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        return db

    # -- QC --------------------------------------------------------------------------
    def record_qc(self, sha256: str, path: str, species: str | None, payload: dict) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO qc(sha256, created, path, species, payload) VALUES (?,?,?,?,?)",
                       (sha256, time.time(), path, species, json.dumps(payload)))

    def latest_qc(self, sha256: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM qc WHERE sha256=? ORDER BY id DESC LIMIT 1",
                             (sha256,)).fetchone()
        return json.loads(row["payload"]) if row else None

    # -- gate ------------------------------------------------------------------------
    def record_gate(self, sha256: str, session: str, decision: str, payload: dict) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO gate(sha256, created, session, decision, payload) VALUES (?,?,?,?,?)",
                       (sha256, time.time(), session, decision, json.dumps(payload)))

    def latest_gate(self, sha256: str, session: str | None = None) -> dict | None:
        query = "SELECT created, session, decision, payload FROM gate WHERE sha256=?"
        params: list = [sha256]
        if session is not None:
            query += " AND session=?"
            params.append(session)
        with self._connect() as db:
            row = db.execute(query + " ORDER BY id DESC LIMIT 1", params).fetchone()
        if not row:
            return None
        out = json.loads(row["payload"])
        out.update({"decision": row["decision"], "created": row["created"], "session": row["session"]})
        return out

    def record_override(self, sha256: str, decision: str, who: str, reason: str) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO override(sha256, created, decision, who, reason) VALUES (?,?,?,?,?)",
                       (sha256, time.time(), decision, who, reason))

    def latest_override(self, sha256: str) -> dict | None:
        """The override a person has in force for this file, or None (none made, or the last one cleared)."""
        with self._connect() as db:
            row = db.execute("SELECT created, decision, who, reason FROM override WHERE sha256=? "
                             "ORDER BY id DESC LIMIT 1", (sha256,)).fetchone()
        if not row or row["decision"] == OVERRIDE_CLEAR:
            return None
        return dict(row)

    def effective_decision(self, sha256: str, session: str | None = None) -> dict | None:
        """The decision that counts for this file.

        A person's override stands for this exact file until a person changes or clears it. Running
        the gate again does not replace it: the gate would only repeat what the person already saw.
        Without an override the latest gate result counts. With `session`, only gate results from
        that server session count (overrides always do).
        """
        override = self.latest_override(sha256)
        if override:
            return {"decision": override["decision"], "decided_by": f"person:{override['who'] or 'unknown'}",
                    "reason": override["reason"] or "manual override", "created": override["created"],
                    "override": True}
        return self.latest_gate(sha256, session)

    # -- result cache ----------------------------------------------------------------
    def cache_get(self, key: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def cache_put(self, key: str, kind: str, payload: dict) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO cache(key, kind, created, payload) VALUES (?,?,?,?)",
                       (key, kind, time.time(), json.dumps(payload)))

    # -- jobs ------------------------------------------------------------------------
    def job_add(self, job_id: str, key: str, kind: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO job_index(job_id, key, kind, created) VALUES (?,?,?,?)",
                       (job_id, key, kind, time.time()))

    def jobs_for_key(self, key: str) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT job_id FROM job_index WHERE key=? ORDER BY created DESC", (key,)).fetchall()
        return [row["job_id"] for row in rows]
