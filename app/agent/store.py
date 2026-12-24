from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .envelope import now_iso, parse_utc, utc_now
from .errors import VALID_STATUSES, AgentError
from .models import JobEvent, JobRecord

SCHEMA_VERSION = 1

_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
      version INTEGER PRIMARY KEY,
      applied_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS jobs (
      job_id TEXT PRIMARY KEY,
      status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','cancelled')),
      stage TEXT NOT NULL DEFAULT 'queued',
      progress INTEGER NOT NULL DEFAULT 5 CHECK (progress BETWEEN 0 AND 100),
      message TEXT NOT NULL DEFAULT '',
      source TEXT NOT NULL,
      title TEXT,
      platform TEXT,
      request_json TEXT NOT NULL,
      request_fingerprint TEXT NOT NULL,
      idempotency_key TEXT,
      relation_json TEXT,
      parent_job_id TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      started_at TEXT,
      finished_at TEXT,
      heartbeat_at TEXT,
      worker_pid INTEGER,
      cancel_requested INTEGER NOT NULL DEFAULT 0,
      error_json TEXT,
      result_path TEXT,
      workdir TEXT,
      summary_provider TEXT,
      degraded INTEGER,
      schema_version INTEGER NOT NULL DEFAULT 1
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotency
      ON jobs(idempotency_key) WHERE idempotency_key IS NOT NULL
    """,
    "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at)",
    """
    CREATE TABLE IF NOT EXISTS job_events (
      seq INTEGER PRIMARY KEY AUTOINCREMENT,
      job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
      ts TEXT NOT NULL,
      stage TEXT NOT NULL,
      message TEXT NOT NULL,
      data_json TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_job_events_job_seq ON job_events(job_id, seq)",
)

_JOB_COLUMNS = (
    "job_id, status, stage, progress, message, source, title, platform, request_json, "
    "request_fingerprint, idempotency_key, relation_json, parent_job_id, created_at, updated_at, "
    "started_at, finished_at, heartbeat_at, worker_pid, cancel_requested, error_json, "
    "result_path, workdir, summary_provider, degraded, schema_version"
)


def _json_or_none(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _schema_newer_error(max_version: int, db_path: Path | None = None) -> AgentError:
    details: dict[str, Any] = {
        "reason": "schema_version_newer",
        "database_schema_version": int(max_version),
        "supported_schema_version": SCHEMA_VERSION,
    }
    if db_path is not None:
        details["db_path"] = str(db_path)
    return AgentError(
        "runtime_error",
        (
            f"Agent database schema version {int(max_version)} is newer than supported version "
            f"{SCHEMA_VERSION} (schema_version_newer). Upgrade Vivid to a version that supports this "
            "database, or use a different data directory."
        ),
        details=details,
        retryable=False,
    )


def _database_unavailable_error(exc: BaseException, *, reason: str = "database_unreadable") -> AgentError:
    return AgentError(
        "runtime_error",
        (
            f"Agent database is corrupt or unreadable ({type(exc).__name__}: {exc}). "
            "Restore the database from a backup or use a different data directory."
        ),
        details={"reason": reason, "error_type": type(exc).__name__},
        retryable=False,
    )


def _read_schema_max_version(conn: sqlite3.Connection) -> int | None:
    """Maximum applied migration version, or None when schema_migrations does not exist yet."""
    try:
        row = conn.execute("SELECT MAX(version) AS max_version FROM schema_migrations").fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return None
        raise
    if row is None:
        return None
    value = row[0]
    return int(value) if value is not None else None


def _probe_unreadable(probe: dict[str, Any], exc: BaseException, *, stage: str) -> dict[str, Any]:
    probe["state"] = "unreadable"
    probe["readable"] = False
    probe["integrity"] = "unreadable"
    probe["schema"]["compatible"] = False
    probe["schema"]["state"] = "unreadable"
    probe["error"] = {
        "code": "runtime_error",
        "message": (
            f"Agent database is corrupt or unreadable ({type(exc).__name__}: {exc}); queue counts are unavailable. "
            "Restore the database from a backup or use a different data directory."
        ),
        "retryable": False,
        "details": {"reason": "database_unreadable", "state": "unreadable", "stage": stage, "error_type": type(exc).__name__},
    }
    return probe


class AgentStore:
    """Short-lived SQLite connections for the agent job runtime.

    Every write goes through an explicit ``BEGIN IMMEDIATE`` transaction so
    multiple CLI/MCP/worker processes sharing one database stay serialised.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    # ------------------------------------------------------------------ connections
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            # Every open (read or write) refuses a database written by a newer schema. A DB
            # created by this or an older runtime (or one without schema_migrations yet) passes.
            self._assert_schema_supported(conn)
            yield conn
        finally:
            conn.close()

    def _assert_schema_supported(self, conn: sqlite3.Connection) -> None:
        max_version = _read_schema_max_version(conn)
        if max_version is not None and max_version > SCHEMA_VERSION:
            raise _schema_newer_error(max_version, self.db_path)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                conn.execute("COMMIT")

    # ------------------------------------------------------------------ schema
    def exists(self) -> bool:
        return self.db_path.is_file()

    def initialize(self) -> None:
        if self.exists():
            # Reject a forward-incompatible DB before any PRAGMA that can write (journal_mode).
            with self._connect() as conn:
                self._assert_schema_supported(conn)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        with self._write() as conn:
            for statement in _DDL_STATEMENTS:
                conn.execute(statement)
            applied = conn.execute(
                "SELECT version FROM schema_migrations WHERE version=?", (SCHEMA_VERSION,)
            ).fetchone()
            if applied is None:
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, now_iso()),
                )

    def schema_versions(self) -> list[int]:
        if not self.exists():
            return []
        with self._connect() as conn:
            try:
                rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).lower():
                    return []
                raise
        return [int(row["version"]) for row in rows]

    def journal_mode(self) -> str | None:
        if not self.exists():
            return None
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row is not None else None

    def _ro_uri(self) -> str:
        """Read-only URI that never creates -wal/-shm sidecars when no live WAL exists.

        A database whose header records WAL journal mode can make SQLite create empty
        ``-wal``/``-shm`` files on a plain ``mode=ro`` open (and truly corrupt files may not
        even have a WAL). When there is no non-empty ``-wal`` sidecar, ``immutable=1`` reads
        only the main file. If a live WAL exists it is honoured via a normal read-only open.
        """
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        wal = self.db_path.with_name(self.db_path.name + "-wal")
        shm = self.db_path.with_name(self.db_path.name + "-shm")
        try:
            # A live WAL is only usable without creating sidecars when its shared-memory index
            # already exists (an active or cleanly closed WAL connection). Otherwise read the
            # main file immutably: read-only is guaranteed even if WAL frames are not visible.
            has_live_wal = wal.is_file() and wal.stat().st_size > 0 and shm.is_file()
        except OSError:
            has_live_wal = False
        if not has_live_wal:
            uri += "&immutable=1"
        return uri

    def probe_readonly(self) -> dict[str, Any]:
        """Read-only database health probe used by doctor.

        Never creates, repairs or writes the database. Distinguishes a missing database
        (legitimate: zeros, ready) from an existing database that is corrupt/unreadable or
        written by a newer schema (errors, not-ready, queue unavailable).
        """
        schema: dict[str, Any] = {
            "supported_version": SCHEMA_VERSION,
            "versions": [],
            "max_version": None,
            "compatible": True,
            "state": "missing",
        }
        probe: dict[str, Any] = {
            "exists": self.db_path.is_file(),
            "state": "missing",
            "readable": True,
            "integrity": "missing",
            "schema": schema,
            "error": None,
        }
        if not probe["exists"]:
            return probe
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self._ro_uri(), uri=True, timeout=5.0)
            conn.execute("PRAGMA busy_timeout=5000")
            # 1) readability + integrity: light check that never modifies the file.
            try:
                rows = conn.execute("PRAGMA quick_check(1)").fetchall()
                messages = [str(row[0]) for row in rows] if rows else []
            except sqlite3.Error as exc:
                return _probe_unreadable(probe, exc, stage="quick_check")
            if messages != ["ok"]:
                probe["state"] = "corrupt"
                probe["readable"] = True
                probe["integrity"] = "failed"
                schema["compatible"] = False
                schema["state"] = "unchecked"
                probe["integrity_messages"] = messages[:5]
                probe["error"] = {
                    "code": "runtime_error",
                    "message": (
                        "Agent database failed the integrity check (database_corrupt); queue counts are unavailable. "
                        "Restore the database from a backup or use a different data directory."
                    ),
                    "retryable": False,
                    "details": {"reason": "database_corrupt", "state": "corrupt"},
                }
                return probe
            probe["integrity"] = "ok"
            # 2) schema compatibility: schema_migrations max version and required tables.
            try:
                tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            except sqlite3.Error as exc:
                return _probe_unreadable(probe, exc, stage="schema")
            missing_tables = sorted({"jobs", "job_events", "schema_migrations"} - tables)
            versions: list[int] = []
            if not missing_tables:
                try:
                    versions = sorted({int(row[0]) for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()})
                except sqlite3.Error as exc:
                    return _probe_unreadable(probe, exc, stage="schema")
            max_version = max(versions) if versions else 0
            schema["versions"] = versions
            schema["max_version"] = max_version if not missing_tables else None
            if missing_tables:
                probe["state"] = "schema_incompatible"
                schema["compatible"] = False
                schema["state"] = "incompatible"
                probe["error"] = {
                    "code": "runtime_error",
                    "message": (
                        "Agent database schema is not compatible with this runtime (missing tables: "
                        + ", ".join(missing_tables)
                        + "). Re-run the agent command to initialize it, or use a different data directory."
                    ),
                    "retryable": False,
                    "details": {"reason": "schema_incompatible", "state": "schema_incompatible", "missing_tables": missing_tables},
                }
                return probe
            if max_version > SCHEMA_VERSION:
                probe["state"] = "schema_newer"
                schema["compatible"] = False
                schema["state"] = "newer"
                err = _schema_newer_error(max_version, self.db_path)
                probe["error"] = err.to_dict()
                return probe
            schema["state"] = "ok" if max_version == SCHEMA_VERSION else "outdated"
            probe["state"] = "ok"
            return probe
        except sqlite3.Error as exc:
            return _probe_unreadable(probe, exc, stage="open")
        finally:
            if conn is not None:
                conn.close()

    def queue_stats_readonly(self) -> dict[str, int]:
        """Read queue counts without creating or writing the database.

        A missing database is legitimately empty. An existing database that cannot be read
        (corrupt / unreadable / newer schema) raises a structured ``AgentError`` instead of
        pretending the queue is empty.
        """
        counts = {status: 0 for status in VALID_STATUSES}
        if not self.exists():
            return counts
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self._ro_uri(), uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000")
            self._assert_schema_supported(conn)
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
            for status, n in rows:
                if status in counts:
                    counts[status] = int(n)
        except AgentError:
            raise
        except sqlite3.Error as exc:
            raise _database_unavailable_error(exc) from exc
        finally:
            if conn is not None:
                conn.close()
        return counts

    # ------------------------------------------------------------------ row helpers
    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        keys = set(row.keys())
        rowid = int(row["_rowid"]) if "_rowid" in keys else None
        try:
            request = json.loads(row["request_json"] or "{}")
        except (TypeError, ValueError):
            request = {}
        if not isinstance(request, dict):
            request = {}
        return JobRecord(
            job_id=row["job_id"],
            status=row["status"],
            stage=row["stage"],
            progress=int(row["progress"]),
            message=row["message"] or "",
            source=row["source"],
            title=row["title"],
            platform=row["platform"],
            request=request,
            fingerprint=row["request_fingerprint"],
            idempotency_key=row["idempotency_key"],
            relation=_json_or_none(row["relation_json"]),
            parent_job_id=row["parent_job_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            heartbeat_at=row["heartbeat_at"],
            worker_pid=int(row["worker_pid"]) if row["worker_pid"] is not None else None,
            cancel_requested=bool(row["cancel_requested"]),
            error=_json_or_none(row["error_json"]),
            result_path=row["result_path"],
            workdir=row["workdir"],
            summary_provider=row["summary_provider"],
            degraded=int(row["degraded"]) if row["degraded"] is not None else None,
            schema_version=int(row["schema_version"]),
            rowid=rowid,
        )

    def _row_to_event(self, row: sqlite3.Row) -> JobEvent:
        return JobEvent(
            seq=int(row["seq"]),
            ts=row["ts"],
            stage=row["stage"],
            message=row["message"] or "",
            job_id=row["job_id"],
            data=_json_or_none(row["data_json"]),
        )

    def _append_event(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        ts: str,
        stage: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> int:
        cursor = conn.execute(
            "INSERT INTO job_events(job_id, ts, stage, message, data_json) VALUES (?, ?, ?, ?, ?)",
            (job_id, ts, str(stage), str(message), _dumps(data) if data is not None else None),
        )
        return int(cursor.lastrowid or 0)

    def _fetch_job(self, conn: sqlite3.Connection, job_id: str) -> JobRecord | None:
        row = conn.execute(
            f"SELECT rowid AS _rowid, {_JOB_COLUMNS} FROM jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        return self._row_to_job(row) if row is not None else None

    # ------------------------------------------------------------------ reads
    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            return self._fetch_job(conn, job_id)

    def list_active_jobs(self) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT rowid AS _rowid, {_JOB_COLUMNS} FROM jobs WHERE status IN ('queued','running') ORDER BY rowid ASC"
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def list_jobs(
        self, *, status: str | None, limit: int, cursor: tuple[str, int] | None
    ) -> tuple[list[JobRecord], bool]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if cursor is not None:
            created_at, rowid = cursor
            clauses.append("(created_at < ? OR (created_at = ? AND rowid < ?))")
            params.extend([created_at, created_at, rowid])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT rowid AS _rowid, {_JOB_COLUMNS} FROM jobs {where} "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?"
        )
        params.append(limit + 1)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        has_more = len(rows) > limit
        return [self._row_to_job(row) for row in rows[:limit]], has_more

    def stats(self) -> dict[str, int]:
        counts = {status: 0 for status in VALID_STATUSES}
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        for row in rows:
            if row["status"] in counts:
                counts[row["status"]] = int(row["n"])
        return counts

    def latest_events(self, job_id: str, limit: int) -> list[JobEvent]:
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, job_id, ts, stage, message, data_json FROM job_events "
                "WHERE job_id=? ORDER BY seq DESC LIMIT ?",
                (job_id, limit),
            ).fetchall()
        return [self._row_to_event(row) for row in reversed(rows)]

    def events_after(self, job_id: str, after_seq: int, limit: int) -> tuple[list[JobEvent], bool]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, job_id, ts, stage, message, data_json FROM job_events "
                "WHERE job_id=? AND seq > ? ORDER BY seq ASC LIMIT ?",
                (job_id, after_seq, limit + 1),
            ).fetchall()
        has_more = len(rows) > limit
        return [self._row_to_event(row) for row in rows[:limit]], has_more

    # ------------------------------------------------------------------ create / idempotency
    def create_job(
        self,
        *,
        job_id: str,
        source: str,
        request: dict[str, Any],
        request_json: str,
        fingerprint: str,
        idempotency_key: str | None,
        relation: dict[str, Any] | None,
        parent_job_id: str | None,
    ) -> tuple[JobRecord, bool, str | None]:
        """Insert a queued job atomically.

        Returns ``(job, created, conflict_existing_job_id)``. When an existing
        idempotency key matches the fingerprint the existing job is returned
        with ``created=False``; when it differs, ``conflict_existing_job_id``
        names the existing job.
        """
        ts = now_iso()
        with self._write() as conn:
            if idempotency_key is not None:
                existing_row = conn.execute(
                    f"SELECT rowid AS _rowid, {_JOB_COLUMNS} FROM jobs WHERE idempotency_key=?",
                    (idempotency_key,),
                ).fetchone()
                if existing_row is not None:
                    existing = self._row_to_job(existing_row)
                    if existing.fingerprint == fingerprint:
                        return existing, False, None
                    return existing, False, existing.job_id
            relation_json = _dumps(relation) if relation is not None else None
            conn.execute(
                "INSERT INTO jobs(job_id, status, stage, progress, message, source, request_json, "
                "request_fingerprint, idempotency_key, relation_json, parent_job_id, created_at, "
                "updated_at, heartbeat_at, worker_pid, cancel_requested, schema_version) "
                "VALUES (?, 'queued', 'queued', 5, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, -1, 0, ?)",
                (
                    job_id,
                    "任务已排队",
                    source,
                    request_json,
                    fingerprint,
                    idempotency_key,
                    relation_json,
                    parent_job_id,
                    ts,
                    ts,
                    ts,
                    SCHEMA_VERSION,
                ),
            )
            event_data: dict[str, Any] = {"source": source}
            if relation is not None:
                event_data["relation"] = relation
            self._append_event(conn, job_id, ts, "queued", "任务已排队", event_data)
            job = self._fetch_job(conn, job_id)
            assert job is not None
            return job, True, None

    def attach_spawned_pid(self, job_id: str, pid: int) -> None:
        ts = now_iso()
        with self._write() as conn:
            conn.execute(
                "UPDATE jobs SET worker_pid=?, heartbeat_at=?, updated_at=? "
                "WHERE job_id=? AND status='queued' AND worker_pid=-1",
                (pid, ts, ts, job_id),
            )

    def mark_spawn_failed(self, job_id: str, error: dict[str, Any]) -> bool:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None or row.status != "queued":
                return False
            conn.execute(
                "UPDATE jobs SET status='failed', progress=100, message=?, finished_at=?, updated_at=?, "
                "worker_pid=NULL, error_json=? WHERE job_id=? AND status='queued'",
                (error.get("message", "任务进程启动失败"), ts, ts, _dumps(error), job_id),
            )
            self._append_event(
                conn, job_id, ts, "dispatch_failed", "任务进程启动失败", {"code": error.get("code")}
            )
            self._append_event(
                conn, job_id, ts, "failed", error.get("message", "任务进程启动失败"), {"error": error}
            )
            return True

    # ------------------------------------------------------------------ worker lifecycle
    def register_worker(self, job_id: str, pid: int) -> None:
        ts = now_iso()
        with self._write() as conn:
            conn.execute(
                "UPDATE jobs SET worker_pid=?, heartbeat_at=?, updated_at=? "
                "WHERE job_id=? AND status='queued'",
                (pid, ts, ts, job_id),
            )

    def heartbeat(self, job_id: str, pid: int) -> bool:
        ts = now_iso()
        with self._write() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET heartbeat_at=? WHERE job_id=? AND worker_pid=? "
                "AND status IN ('queued','running')",
                (ts, job_id, pid),
            )
            return cursor.rowcount > 0

    def try_claim(self, job_id: str, pid: int, max_workers: int) -> str:
        """Attempt to move a queued job to running respecting the worker slot limit.

        Returns one of ``claimed``, ``wait``, ``not_ready``, ``missing``.
        """
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return "missing"
            if row.status != "queued" or row.cancel_requested:
                return "not_ready"
            running = int(
                conn.execute("SELECT COUNT(*) FROM jobs WHERE status='running'").fetchone()[0]
            )
            if running >= max_workers:
                conn.execute(
                    "UPDATE jobs SET worker_pid=?, heartbeat_at=?, updated_at=? "
                    "WHERE job_id=? AND status='queued'",
                    (pid, ts, ts, job_id),
                )
                return "wait"
            cursor = conn.execute(
                "UPDATE jobs SET status='running', stage='preparing', progress=15, message=?, "
                "started_at=?, updated_at=?, heartbeat_at=?, worker_pid=? "
                "WHERE job_id=? AND status='queued' AND cancel_requested=0",
                ("worker 已接管任务", ts, ts, ts, pid, job_id),
            )
            if cursor.rowcount == 0:
                return "not_ready"
            self._append_event(
                conn, job_id, ts, "preparing", "worker 已接管任务", {"worker_pid": pid}
            )
            return "claimed"

    def record_progress(
        self,
        job_id: str,
        pid: int,
        *,
        stage: str,
        message: str,
        data: dict[str, Any] | None,
        progress: int,
        workdir: str | None = None,
        title: str | None = None,
        platform: str | None = None,
    ) -> bool:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None or row.status != "running":
                return False
            if row.worker_pid is not None and row.worker_pid != pid:
                return False
            bounded = max(0, min(100, int(progress)))
            conn.execute(
                "UPDATE jobs SET stage=?, message=?, progress=MAX(progress, ?), updated_at=?, heartbeat_at=?, "
                "workdir=COALESCE(?, workdir), title=COALESCE(?, title), platform=COALESCE(?, platform) "
                "WHERE job_id=? AND status='running'",
                (
                    str(stage),
                    str(message)[:2000],
                    bounded,
                    ts,
                    ts,
                    workdir,
                    title,
                    platform,
                    job_id,
                ),
            )
            self._append_event(conn, job_id, ts, str(stage), str(message)[:2000], data)
            return True

    def _settle_cancel_while_running(
        self, conn: sqlite3.Connection, job_id: str, ts: str, *, reason: str
    ) -> JobRecord | None:
        cursor = conn.execute(
            "UPDATE jobs SET status='cancelled', stage='cancelled', message=?, finished_at=?, updated_at=?, "
            "worker_pid=NULL, error_json=NULL WHERE job_id=? AND status='running'",
            ("任务已取消", ts, ts, job_id),
        )
        if cursor.rowcount == 0:
            return None
        self._append_event(conn, job_id, ts, "cancelled", "任务已取消", {"reason": reason})
        return self._fetch_job(conn, job_id)

    def finish_completed(
        self,
        job_id: str,
        pid: int,
        *,
        result_path: str,
        title: str | None,
        platform: str | None,
        workdir: str | None,
        summary_provider: str | None,
        degraded: bool | None,
    ) -> tuple[JobRecord | None, str]:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return None, "missing"
            if row.status != "running":
                return row, "already_terminal"
            if row.cancel_requested:
                settled = self._settle_cancel_while_running(conn, job_id, ts, reason="cancel_requested")
                return settled or self._fetch_job(conn, job_id), "cancelled"
            cursor = conn.execute(
                "UPDATE jobs SET status='completed', stage='completed', progress=100, message=?, "
                "finished_at=?, updated_at=?, worker_pid=NULL, error_json=NULL, result_path=?, title=?, "
                "platform=?, workdir=?, summary_provider=?, degraded=? "
                "WHERE job_id=? AND status='running' AND cancel_requested=0",
                (
                    "任务已完成",
                    ts,
                    ts,
                    result_path,
                    title,
                    platform,
                    workdir,
                    summary_provider,
                    None if degraded is None else (1 if degraded else 0),
                    job_id,
                ),
            )
            if cursor.rowcount == 0:
                refreshed = self._fetch_job(conn, job_id)
                if refreshed is not None and refreshed.status == "running" and refreshed.cancel_requested:
                    settled = self._settle_cancel_while_running(
                        conn, job_id, ts, reason="cancel_requested"
                    )
                    return settled or self._fetch_job(conn, job_id), "cancelled"
                return refreshed, "already_terminal"
            self._append_event(
                conn,
                job_id,
                ts,
                "completed",
                "任务已完成",
                {"workdir": workdir, "result_path": result_path},
            )
            return self._fetch_job(conn, job_id), "completed"

    def finish_failed(
        self,
        job_id: str,
        pid: int,
        error: dict[str, Any],
        *,
        workdir: str | None = None,
        title: str | None = None,
        platform: str | None = None,
    ) -> tuple[JobRecord | None, str]:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return None, "missing"
            if row.status != "running":
                return row, "already_terminal"
            if row.cancel_requested:
                settled = self._settle_cancel_while_running(conn, job_id, ts, reason="cancel_requested")
                return settled or self._fetch_job(conn, job_id), "cancelled"
            cursor = conn.execute(
                "UPDATE jobs SET status='failed', progress=100, message=?, finished_at=?, updated_at=?, "
                "worker_pid=NULL, error_json=?, workdir=COALESCE(?, workdir), title=COALESCE(?, title), "
                "platform=COALESCE(?, platform) "
                "WHERE job_id=? AND status='running' AND cancel_requested=0",
                (
                    str(error.get("message") or "任务失败"),
                    ts,
                    ts,
                    _dumps(error),
                    workdir,
                    title,
                    platform,
                    job_id,
                ),
            )
            if cursor.rowcount == 0:
                refreshed = self._fetch_job(conn, job_id)
                if refreshed is not None and refreshed.status == "running" and refreshed.cancel_requested:
                    settled = self._settle_cancel_while_running(
                        conn, job_id, ts, reason="cancel_requested"
                    )
                    return settled or self._fetch_job(conn, job_id), "cancelled"
                return refreshed, "already_terminal"
            self._append_event(
                conn, job_id, ts, "failed", str(error.get("message") or "任务失败"), {"error": error}
            )
            return self._fetch_job(conn, job_id), "failed"

    def clear_worker_pid(self, job_id: str, pid: int) -> None:
        ts = now_iso()
        with self._write() as conn:
            conn.execute(
                "UPDATE jobs SET worker_pid=NULL, updated_at=? WHERE job_id=? AND worker_pid=? "
                "AND status IN ('queued','running')",
                (ts, job_id, pid),
            )

    # ------------------------------------------------------------------ cancel
    def cancel_queued(self, job_id: str) -> JobRecord | None:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return None
            if row.status != "queued":
                return row
            conn.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', message=?, finished_at=?, "
                "updated_at=?, worker_pid=NULL, error_json=NULL WHERE job_id=? AND status='queued'",
                ("任务已取消", ts, ts, job_id),
            )
            self._append_event(conn, job_id, ts, "cancelled", "任务已取消", {"reason": "cancel_queued"})
            return self._fetch_job(conn, job_id)

    def request_cancel_running(self, job_id: str) -> JobRecord | None:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return None
            if row.status != "running":
                return row
            if not row.cancel_requested:
                conn.execute(
                    "UPDATE jobs SET cancel_requested=1, updated_at=? WHERE job_id=? AND status='running'",
                    (ts, job_id),
                )
                self._append_event(
                    conn,
                    job_id,
                    ts,
                    "cancel_requested",
                    "已请求取消任务",
                    {"worker_pid": row.worker_pid},
                )
            return self._fetch_job(conn, job_id)

    def force_cancel_running(self, job_id: str) -> tuple[JobRecord | None, bool]:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None:
                return None, False
            if row.status != "running":
                return row, False
            settled = self._settle_cancel_while_running(conn, job_id, ts, reason="cancel_running")
            return settled or self._fetch_job(conn, job_id), settled is not None

    # ------------------------------------------------------------------ recovery
    def recover_mark_failed(self, job_id: str, error: dict[str, Any]) -> bool:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None or row.status != "running":
                return False
            conn.execute(
                "UPDATE jobs SET status='failed', progress=100, message=?, finished_at=?, updated_at=?, "
                "worker_pid=NULL, error_json=? WHERE job_id=? AND status='running'",
                (str(error.get("message") or "任务进程已中断"), ts, ts, _dumps(error), job_id),
            )
            self._append_event(
                conn,
                job_id,
                ts,
                "interrupted",
                str(error.get("message") or "任务进程已中断"),
                {"code": error.get("code"), "from_stage": row.stage, "previous_worker_pid": row.worker_pid},
            )
            return True

    def recover_cancel_queued(self, job_id: str) -> bool:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None or row.status != "queued" or not row.cancel_requested:
                return False
            conn.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', message=?, finished_at=?, "
                "updated_at=?, worker_pid=NULL, error_json=NULL "
                "WHERE job_id=? AND status='queued' AND cancel_requested=1",
                ("任务已取消", ts, ts, job_id),
            )
            self._append_event(conn, job_id, ts, "cancelled", "任务已取消", {"reason": "cancel_requested"})
            return True

    def recover_claim_queued(self, job_id: str, old_pid: int | None) -> bool:
        ts = now_iso()
        with self._write() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET worker_pid=-1, heartbeat_at=?, updated_at=? "
                "WHERE job_id=? AND status='queued' AND cancel_requested=0 "
                "AND (worker_pid IS NULL OR worker_pid=?)",
                (ts, ts, job_id, old_pid),
            )
            if cursor.rowcount == 0:
                return False
            self._append_event(
                conn,
                job_id,
                ts,
                "dispatch_retry",
                "重新派发任务进程",
                {"previous_worker_pid": old_pid},
            )
            return True

    def recover_mark_spawn_failed(self, job_id: str, error: dict[str, Any]) -> bool:
        ts = now_iso()
        with self._write() as conn:
            row = self._fetch_job(conn, job_id)
            if row is None or row.status != "queued":
                return False
            conn.execute(
                "UPDATE jobs SET status='failed', progress=100, message=?, finished_at=?, updated_at=?, "
                "worker_pid=NULL, error_json=? WHERE job_id=? AND status='queued'",
                (str(error.get("message") or "任务进程启动失败"), ts, ts, _dumps(error), job_id),
            )
            self._append_event(
                conn,
                job_id,
                ts,
                "dispatch_failed",
                "任务进程启动失败",
                {"code": error.get("code")},
            )
            self._append_event(conn, job_id, ts, "failed", str(error.get("message")), {"error": error})
            return True


def heartbeat_is_fresh(heartbeat_at: str | None, *, stale_seconds: float, now=None) -> bool:
    """True when the heartbeat is present and within the staleness window."""
    stamp = parse_utc(heartbeat_at)
    if stamp is None:
        return False
    reference = now or utc_now()
    return (reference - stamp).total_seconds() <= float(stale_seconds)


def heartbeat_expired(heartbeat_at: str | None, *, stale_seconds: float, now=None) -> bool:
    """True only when a recorded heartbeat is older than the staleness window.

    A missing/unparsable heartbeat is not "expired": callers fall back to PID
    liveness, which keeps a live worker from being misclassified while still
    catching running rows that have no PID at all.
    """
    stamp = parse_utc(heartbeat_at)
    if stamp is None:
        return False
    reference = now or utc_now()
    return (reference - stamp).total_seconds() > float(stale_seconds)
