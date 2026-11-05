"""SQLite schema and queries for the content store (see ``clef_server.store`` for the model)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    id              TEXT PRIMARY KEY,
    parent_id       TEXT REFERENCES artifacts(id),   -- NULL = a fresh upload
    root_id         TEXT NOT NULL,                   -- first version of this lineage
    version         INTEGER NOT NULL,                -- 1 for a fresh upload, parent + 1 after
    status          TEXT NOT NULL,                   -- open | complete | abandoned
    title           TEXT,
    source          TEXT,                            -- who sent it (device, app, user...)
    meta            TEXT,                            -- JSON
    created_at      REAL NOT NULL,
    completed_at    REAL,
    record_count    INTEGER NOT NULL DEFAULT 0,
    manifest_sha256 TEXT                             -- hash over the member records at commit
);
CREATE INDEX IF NOT EXISTS ix_artifacts_parent  ON artifacts(parent_id);
CREATE INDEX IF NOT EXISTS ix_artifacts_root    ON artifacts(root_id);
CREATE INDEX IF NOT EXISTS ix_artifacts_created ON artifacts(created_at);

CREATE TABLE IF NOT EXISTS records (
    id            TEXT PRIMARY KEY,
    artifact_id   TEXT NOT NULL REFERENCES artifacts(id),  -- the version that introduced it
    kind          TEXT NOT NULL,   -- text | image | audio | video | video_frame | file
    mime          TEXT NOT NULL,
    name          TEXT,
    content       TEXT,            -- inline text (small text only)
    blob          TEXT,            -- file path relative to the store folder
    size          INTEGER NOT NULL,
    sha256        TEXT NOT NULL,
    derived_from  TEXT REFERENCES records(id),  -- a frame/soundtrack -> its video
    replaces      TEXT REFERENCES records(id),  -- in a revision: the record this one modifies
    ref           TEXT,            -- the client's own id for this record, for commit checks
    meta          TEXT,            -- JSON (frame time, dimensions, duration...)
    embed_status  TEXT NOT NULL,   -- pending | done | skipped | error
    embed_model   TEXT,
    embed_dim     INTEGER,
    embedding     BLOB,            -- float32, L2-normalised
    embed_error   TEXT,
    embedded_at   REAL,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_records_artifact ON records(artifact_id);
CREATE INDEX IF NOT EXISTS ix_records_embed    ON records(embed_status);
CREATE INDEX IF NOT EXISTS ix_records_sha      ON records(sha256);
CREATE INDEX IF NOT EXISTS ix_records_derived  ON records(derived_from);

-- Which records make up each artifact version. Unchanged records are shared between versions.
CREATE TABLE IF NOT EXISTS artifact_records (
    artifact_id TEXT NOT NULL REFERENCES artifacts(id),
    record_id   TEXT NOT NULL REFERENCES records(id),
    position    INTEGER NOT NULL,
    PRIMARY KEY (artifact_id, record_id)
);
CREATE INDEX IF NOT EXISTS ix_members_record ON artifact_records(record_id);
"""

RECORD_COLUMNS = ("id, artifact_id, kind, mime, name, content, blob, size, sha256, derived_from, replaces, ref, "
                  "meta, embed_status, embed_model, embed_dim, embed_error, embedded_at, created_at")


def new_id() -> str:
    """A UUIDv7: random, but sorts by creation time."""
    ms = int(time.time() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")
    value = (ms & ((1 << 48) - 1)) << 80 | (0x7 << 76) | ((rand >> 68) & 0xFFF) << 64 | (0b10 << 62) | (rand & ((1 << 62) - 1))
    return str(uuid.UUID(int=value))


def _loads(value: str | None) -> Any:
    return json.loads(value) if value else None


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    if "meta" in data:
        data["meta"] = _loads(data["meta"]) or {}
    return data


class StoreDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(SCHEMA)
            self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        self.version = 0  # bumped on every embedding change (search cache key)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _q(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, tuple(params)).fetchall()

    def _one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, tuple(params)).fetchone()

    def _tx(self):
        return _Tx(self)

    # ------------------------------------------------------------------ artifacts

    def create_artifact(self, *, parent_id: str | None = None, title: str | None = None,
                        source: str | None = None, meta: dict[str, Any] | None = None,
                        inherit: bool = True, remove: Iterable[str] = ()) -> dict[str, Any]:
        """Open a new artifact. With a parent, its records are carried over (minus ``remove``)."""
        now = time.time()
        artifact_id = new_id()
        with self._tx() as c:
            version, root_id = 1, artifact_id
            if parent_id:
                parent = c.execute("SELECT * FROM artifacts WHERE id=?", (parent_id,)).fetchone()
                if parent is None:
                    raise KeyError(parent_id)
                if parent["status"] != "complete":
                    raise ValueError("only a committed artifact can be revised")
                version, root_id = parent["version"] + 1, parent["root_id"]
                title = title if title is not None else parent["title"]
            c.execute(
                "INSERT INTO artifacts (id, parent_id, root_id, version, status, title, source, meta, created_at)"
                " VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?)",
                (artifact_id, parent_id, root_id, version, title, source, json.dumps(meta or {}), now),
            )
            if parent_id and inherit:
                dropped = self._with_derived(c, set(remove))
                rows = c.execute("SELECT record_id, position FROM artifact_records WHERE artifact_id=? ORDER BY position",
                                 (parent_id,)).fetchall()
                position = 0
                for row in rows:
                    if row["record_id"] in dropped:
                        continue
                    c.execute("INSERT INTO artifact_records (artifact_id, record_id, position) VALUES (?, ?, ?)",
                              (artifact_id, row["record_id"], position))
                    position += 1
        return self.artifact(artifact_id)

    @staticmethod
    def _with_derived(c: sqlite3.Connection, ids: set[str]) -> set[str]:
        """``ids`` plus every record derived from them (a removed video takes its frames along)."""
        out, frontier = set(ids), list(ids)
        while frontier:
            rid = frontier.pop()
            for row in c.execute("SELECT id FROM records WHERE derived_from=?", (rid,)).fetchall():
                if row["id"] not in out:
                    out.add(row["id"])
                    frontier.append(row["id"])
        return out

    def artifact(self, artifact_id: str) -> dict[str, Any] | None:
        return _row(self._one("SELECT * FROM artifacts WHERE id=?", (artifact_id,)))

    def set_status(self, artifact_id: str, status: str, *, manifest: str | None = None) -> None:
        with self._tx() as c:
            count = c.execute("SELECT COUNT(*) FROM artifact_records WHERE artifact_id=?", (artifact_id,)).fetchone()[0]
            c.execute(
                "UPDATE artifacts SET status=?, record_count=?, manifest_sha256=COALESCE(?, manifest_sha256),"
                " completed_at=CASE WHEN ?='complete' THEN ? ELSE completed_at END WHERE id=?",
                (status, count, manifest, status, time.time(), artifact_id),
            )

    def list_artifacts(self, *, limit: int = 50, offset: int = 0, status: str | None = "complete",
                       latest_only: bool = False, root_id: str | None = None) -> list[dict[str, Any]]:
        where, params = [], []
        if status:
            where.append("a.status=?")
            params.append(status)
        if root_id:
            where.append("a.root_id=?")
            params.append(root_id)
        if latest_only:
            where.append("NOT EXISTS (SELECT 1 FROM artifacts c WHERE c.parent_id=a.id AND c.status='complete')")
        sql = ("SELECT a.*, (SELECT GROUP_CONCAT(kind) FROM (SELECT DISTINCT r.kind FROM artifact_records m "
               "JOIN records r ON r.id=m.record_id WHERE m.artifact_id=a.id)) AS kinds FROM artifacts a")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY a.created_at DESC LIMIT ? OFFSET ?"
        out = []
        for row in self._q(sql, [*params, limit, offset]):
            data = _row(row)
            data["kinds"] = sorted((data.get("kinds") or "").split(",")) if data.get("kinds") else []
            out.append(data)
        return out

    def count_artifacts(self, status: str | None = "complete") -> int:
        if status:
            return self._one("SELECT COUNT(*) FROM artifacts WHERE status=?", (status,))[0]
        return self._one("SELECT COUNT(*) FROM artifacts")[0]

    def children(self, artifact_id: str) -> list[dict[str, Any]]:
        return [_row(r) for r in self._q(
            "SELECT id, version, status, created_at, title FROM artifacts WHERE parent_id=? ORDER BY created_at",
            (artifact_id,))]

    def lineage(self, artifact_id: str) -> list[dict[str, Any]]:
        """This artifact and its ancestors, newest first."""
        chain, current = [], artifact_id
        while current:
            row = self._one("SELECT id, parent_id, version, status, created_at, title FROM artifacts WHERE id=?",
                            (current,))
            if row is None:
                break
            chain.append(dict(row))
            current = row["parent_id"]
        return chain

    def abandon_stale(self) -> int:
        """Uploads still open from a previous run can't finish; mark them abandoned."""
        with self._lock:
            return self.conn.execute("UPDATE artifacts SET status='abandoned' WHERE status='open'").rowcount

    # ------------------------------------------------------------------ records

    def add_record(self, artifact_id: str, *, kind: str, mime: str, size: int, sha256: str,
                   name: str | None = None, content: str | None = None, blob: str | None = None,
                   derived_from: str | None = None, replaces: str | None = None, ref: str | None = None,
                   meta: dict[str, Any] | None = None, embed_status: str = "pending") -> dict[str, Any]:
        record_id = new_id()
        with self._tx() as c:
            artifact = c.execute("SELECT status FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
            if artifact is None:
                raise KeyError(artifact_id)
            if artifact["status"] != "open":
                raise ValueError(f"artifact is {artifact['status']}; records can only be added while it is open")
            if replaces:
                if c.execute("SELECT 1 FROM artifact_records WHERE artifact_id=? AND record_id=?",
                             (artifact_id, replaces)).fetchone() is None:
                    raise ValueError(f"replaces={replaces} is not a record of this artifact")
                # The modified record drops out of this version (with anything derived from it).
                dropped = self._with_derived(c, {replaces})
                c.executemany("DELETE FROM artifact_records WHERE artifact_id=? AND record_id=?",
                              [(artifact_id, rid) for rid in dropped])
            c.execute(
                f"INSERT INTO records ({RECORD_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?)",
                (record_id, artifact_id, kind, mime, name, content, blob, size, sha256, derived_from, replaces,
                 ref, json.dumps(meta or {}), embed_status, time.time()),
            )
            position = c.execute("SELECT COALESCE(MAX(position) + 1, 0) FROM artifact_records WHERE artifact_id=?",
                                 (artifact_id,)).fetchone()[0]
            c.execute("INSERT INTO artifact_records (artifact_id, record_id, position) VALUES (?, ?, ?)",
                      (artifact_id, record_id, position))
        return self.record(record_id)

    def remove_members(self, artifact_id: str, record_ids: Iterable[str]) -> int:
        with self._tx() as c:
            dropped = self._with_derived(c, set(record_ids))
            return sum(c.execute("DELETE FROM artifact_records WHERE artifact_id=? AND record_id=?",
                                 (artifact_id, rid)).rowcount for rid in dropped)

    def record(self, record_id: str, *, embedding: bool = False) -> dict[str, Any] | None:
        cols = RECORD_COLUMNS + (", embedding" if embedding else "")
        return _row(self._one(f"SELECT {cols} FROM records WHERE id=?", (record_id,)))

    def members(self, artifact_id: str) -> list[dict[str, Any]]:
        cols = ", ".join(f"r.{c.strip()}" for c in RECORD_COLUMNS.split(","))
        return [_row(r) for r in self._q(
            f"SELECT {cols}, m.position FROM artifact_records m JOIN records r ON r.id=m.record_id "
            "WHERE m.artifact_id=? ORDER BY m.position", (artifact_id,))]

    def record_artifacts(self, record_id: str) -> list[str]:
        return [r[0] for r in self._q("SELECT artifact_id FROM artifact_records WHERE record_id=?", (record_id,))]

    def find_blob(self, sha256: str) -> str | None:
        row = self._one("SELECT blob FROM records WHERE sha256=? AND blob IS NOT NULL LIMIT 1", (sha256,))
        return row[0] if row else None

    # ------------------------------------------------------------------ embeddings

    def pending(self, limit: int = 10000) -> list[str]:
        return [r[0] for r in self._q("SELECT id FROM records WHERE embed_status='pending' ORDER BY created_at LIMIT ?",
                                      (limit,))]

    def set_embedding(self, record_id: str, *, model: str, vector: bytes, dim: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE records SET embed_status='done', embed_model=?, embed_dim=?, embedding=?, embed_error=NULL,"
                " embedded_at=? WHERE id=?", (model, dim, vector, time.time(), record_id))
            self.version += 1

    def set_embed_status(self, record_id: str, status: str, error: str | None = None) -> None:
        with self._lock:
            self.conn.execute("UPDATE records SET embed_status=?, embed_error=? WHERE id=?", (status, error, record_id))

    def reset_embeddings(self, *, status: str = "error") -> int:
        with self._lock:
            n = self.conn.execute("UPDATE records SET embed_status='pending', embed_error=NULL WHERE embed_status=?",
                                  (status,)).rowcount
            return n

    def vectors(self, model: str, dim: int, kinds: Iterable[str] | None = None) -> list[sqlite3.Row]:
        sql = "SELECT id, kind, embedding FROM records WHERE embed_status='done' AND embed_model=? AND embed_dim=?"
        params: list[Any] = [model, dim]
        kinds = list(kinds or [])
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            params += kinds
        return self._q(sql, params)

    # ------------------------------------------------------------------ stats

    def stats(self) -> dict[str, Any]:
        by_kind = {r["kind"]: {"records": r["n"], "bytes": r["bytes"]} for r in self._q(
            "SELECT kind, COUNT(*) AS n, COALESCE(SUM(size), 0) AS bytes FROM records GROUP BY kind")}
        embed = {r["embed_status"]: r["n"] for r in self._q(
            "SELECT embed_status, COUNT(*) AS n FROM records GROUP BY embed_status")}
        artifacts = {r["status"]: r["n"] for r in self._q("SELECT status, COUNT(*) AS n FROM artifacts GROUP BY status")}
        last_error = self._one("SELECT id, embed_error FROM records WHERE embed_status='error' ORDER BY created_at DESC LIMIT 1")
        try:
            db_bytes = self.path.stat().st_size + sum(
                p.stat().st_size for p in (self.path.with_name(self.path.name + s) for s in ("-wal", "-shm")) if p.exists())
        except OSError:
            db_bytes = None
        return {
            "artifacts": artifacts,
            "records": by_kind,
            "embeddings": embed,
            "last_embed_error": dict(last_error) if last_error else None,
            "db_bytes": db_bytes,
        }


class _Tx:
    def __init__(self, db: StoreDB) -> None:
        self.db = db

    def __enter__(self) -> sqlite3.Connection:
        self.db._lock.acquire()
        self.db.conn.execute("BEGIN IMMEDIATE")
        return self.db.conn

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.db.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.db._lock.release()
