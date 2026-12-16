"""SQLite persistence for the local interactive RAG Quality Studio.

The store is deliberately small and single-host: jobs, per-item checkpoints,
append-only usage reservations and versioned gate profiles live in one SQLite
database. Secrets and full model responses are never written here by default;
callers pass already-redacted params/results.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


JOB_STATUSES = {
    "queued",
    "running",
    "succeeded",
    "failed",
    "cancelled",
    "budget_exhausted",
}
TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "budget_exhausted"}


class StudioError(RuntimeError):
    """Base class for expected studio state-machine errors."""


class JobNotFound(StudioError):
    pass


class BudgetExceeded(StudioError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class JobCancelled(StudioError):
    pass


class GateConflict(StudioError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _utcnow()).isoformat(timespec="milliseconds")


def _decode(raw: str | None, default: Any = None) -> Any:
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _safe_error(exc: BaseException | str, limit: int = 800) -> str:
    return str(exc).replace("\r", " ").replace("\n", " ")[:limit]


class StudioStore:
    """Thread-safe-by-connection SQLite store (one short-lived connection per call)."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._schema_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _read(self) -> sqlite3.Connection:
        return self._connect()

    def _init_schema(self) -> None:
        with self._schema_lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        status TEXT NOT NULL,
                        params_json TEXT NOT NULL,
                        idempotency_key TEXT UNIQUE,
                        progress_total INTEGER NOT NULL DEFAULT 0,
                        progress_completed INTEGER NOT NULL DEFAULT 0,
                        error TEXT,
                        result_json TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        max_network_calls INTEGER NOT NULL,
                        max_total_tokens INTEGER NOT NULL,
                        worker_id TEXT,
                        lease_expires_at TEXT,
                        cancel_requested INTEGER NOT NULL DEFAULT 0,
                        resume_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS ix_jobs_status_created
                        ON jobs(status, created_at);
                    CREATE TABLE IF NOT EXISTS job_items (
                        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                        item_key TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        status TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY(job_id, item_key, stage)
                    );
                    CREATE INDEX IF NOT EXISTS ix_items_job
                        ON job_items(job_id, stage);
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                        at_utc TEXT NOT NULL,
                        level TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        message TEXT NOT NULL,
                        data_json TEXT
                    );
                    CREATE INDEX IF NOT EXISTS ix_events_job
                        ON events(job_id, id);
                    CREATE TABLE IF NOT EXISTS usage_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                        stage TEXT NOT NULL,
                        status TEXT NOT NULL,
                        reserved_tokens INTEGER NOT NULL,
                        actual_prompt_tokens INTEGER,
                        actual_completion_tokens INTEGER,
                        actual_cost REAL,
                        error TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS ix_usage_job
                        ON usage_ledger(job_id, status);
                    CREATE TABLE IF NOT EXISTS gate_profiles (
                        version INTEGER PRIMARY KEY,
                        config_json TEXT NOT NULL,
                        note TEXT,
                        created_at TEXT NOT NULL
                    );
                    """
                )
            finally:
                conn.close()

    # ------------------------------------------------------------------ jobs
    def create_job(
        self,
        *,
        kind: str,
        params: dict[str, Any],
        max_network_calls: int,
        max_total_tokens: int,
        idempotency_key: str | None = None,
        total_items: int = 0,
    ) -> dict[str, Any]:
        if not kind or not kind.replace("_", "").replace("-", "").isalnum():
            raise ValueError("kind 不合法")
        if max_network_calls < 1 or max_total_tokens < 1:
            raise ValueError("预算上限必须为正整数")
        if idempotency_key is not None and not (1 <= len(idempotency_key) <= 120):
            raise ValueError("idempotency_key 长度需在 1-120 之间")
        job_id = "job-" + uuid.uuid4().hex[:16]
        now = _iso()
        try:
            with self._write() as conn:
                if idempotency_key:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE idempotency_key=?", (idempotency_key,)
                    ).fetchone()
                    if row is not None:
                        return self._job_dict(row)
                conn.execute(
                    """
                    INSERT INTO jobs(
                        id, kind, status, params_json, idempotency_key,
                        progress_total, created_at, updated_at,
                        max_network_calls, max_total_tokens
                    ) VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        kind,
                        json.dumps(params, ensure_ascii=False, separators=(",", ":")),
                        idempotency_key,
                        max(0, int(total_items)),
                        now,
                        now,
                        int(max_network_calls),
                        int(max_total_tokens),
                    ),
                )
                self._insert_event(
                    conn, job_id, "info", "job_created", "任务已入队", {"kind": kind}
                )
                row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        except sqlite3.IntegrityError:
            if idempotency_key:
                row = self._fetch_job_row(idempotency_key=idempotency_key)
                if row is not None:
                    return self._job_dict(row)
            raise
        return self._job_dict(row)

    def _fetch_job_row(
        self, job_id: str | None = None, idempotency_key: str | None = None
    ) -> sqlite3.Row | None:
        conn = self._read()
        try:
            if job_id is not None:
                return conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return conn.execute(
                "SELECT * FROM jobs WHERE idempotency_key=?", (idempotency_key,)
            ).fetchone()
        finally:
            conn.close()

    def get_job(self, job_id: str) -> dict[str, Any]:
        row = self._fetch_job_row(job_id=job_id)
        if row is None:
            raise JobNotFound(f"任务不存在：{job_id}")
        return self._job_dict(row)

    @staticmethod
    def _job_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "kind": row["kind"],
            "status": row["status"],
            "params": _decode(row["params_json"], {}),
            "idempotency_key": row["idempotency_key"],
            "progress_total": row["progress_total"],
            "progress_completed": row["progress_completed"],
            "error": row["error"],
            "result": _decode(row["result_json"], None),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "max_network_calls": row["max_network_calls"],
            "max_total_tokens": row["max_total_tokens"],
            "cancel_requested": bool(row["cancel_requested"]),
            "resume_count": row["resume_count"],
            "worker_id": row["worker_id"],
            "lease_expires_at": row["lease_expires_at"],
        }

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = self._read()
        try:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
            return [self._job_dict(row) for row in rows]
        finally:
            conn.close()

    def set_total_items(self, job_id: str, total: int) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE jobs SET progress_total=?, updated_at=? WHERE id=?",
                (max(0, int(total)), _iso(), job_id),
            )

    def _insert_event(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        level: str,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO events(job_id, at_utc, level, event_type, message, data_json) VALUES (?,?,?,?,?,?)",
            (
                job_id,
                _iso(),
                level,
                event_type,
                _safe_error(message),
                json.dumps(data, ensure_ascii=False, separators=(",", ":")) if data else None,
            ),
        )

    def add_event(
        self,
        job_id: str,
        event_type: str,
        message: str,
        *,
        level: str = "info",
        data: dict[str, Any] | None = None,
    ) -> None:
        with self._write() as conn:
            self._insert_event(conn, job_id, level, event_type, message, data)

    def list_events(self, job_id: str, limit: int = 100) -> list[dict[str, Any]]:
        conn = self._read()
        try:
            rows = conn.execute(
                "SELECT * FROM events WHERE job_id=? ORDER BY id DESC LIMIT ?",
                (job_id, max(1, min(int(limit), 500))),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "at_utc": row["at_utc"],
                    "level": row["level"],
                    "event_type": row["event_type"],
                    "message": row["message"],
                    "data": _decode(row["data_json"], None),
                }
                for row in reversed(rows)
            ]
        finally:
            conn.close()

    def request_cancel(self, job_id: str) -> dict[str, Any]:
        now = _iso()
        with self._write() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFound(f"任务不存在：{job_id}")
            status = row["status"]
            if status == "queued":
                conn.execute(
                    "UPDATE jobs SET status='cancelled', cancel_requested=1, updated_at=?, finished_at=? WHERE id=?",
                    (now, now, job_id),
                )
                self._insert_event(conn, job_id, "warning", "job_cancelled", "任务在排队阶段已取消")
            elif status == "running":
                conn.execute(
                    "UPDATE jobs SET cancel_requested=1, updated_at=? WHERE id=?",
                    (now, job_id),
                )
                self._insert_event(conn, job_id, "warning", "cancel_requested", "已请求取消，等待当前步骤结束")
            elif status not in TERMINAL_STATUSES:
                raise StudioError(f"无法取消状态为 {status} 的任务")
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job_dict(row)

    def resume_job(self, job_id: str) -> dict[str, Any]:
        now = _iso()
        with self._write() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFound(f"任务不存在：{job_id}")
            if row["status"] not in {"failed", "cancelled"}:
                raise StudioError("只有 failed/cancelled 任务可手动续跑；中断的 running 任务由 worker 自动回收")
            conn.execute(
                """
                UPDATE jobs SET status='queued', error=NULL, result_json=NULL, worker_id=NULL,
                    lease_expires_at=NULL, cancel_requested=0, finished_at=NULL, updated_at=?,
                    resume_count=resume_count+1
                WHERE id=?
                """,
                (now, job_id),
            )
            conn.execute(
                "UPDATE job_items SET status='pending', updated_at=? WHERE job_id=? AND status='pending'",
                (now, job_id),
            )
            # Completed stages are kept. Failed stages become runnable again.
            conn.execute(
                "UPDATE job_items SET status='pending', updated_at=? WHERE job_id=? AND status='failed'",
                (now, job_id),
            )
            self._insert_event(conn, job_id, "info", "job_resumed", "任务已重新排队，已完成阶段将复用")
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job_dict(row)

    def claim_next(self, worker_id: str, lease_seconds: float = 30.0) -> dict[str, Any] | None:
        now_dt = _utcnow()
        now = _iso(now_dt)
        expires = _iso(now_dt + timedelta(seconds=max(1.0, float(lease_seconds))))
        with self._write() as conn:
            # Respect a cancellation request left behind by a crashed worker.
            expired_cancel = conn.execute(
                """
                SELECT id FROM jobs WHERE status='running' AND cancel_requested=1
                AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
                """,
                (now,),
            ).fetchall()
            for row in expired_cancel:
                conn.execute(
                    "UPDATE jobs SET status='cancelled', updated_at=?, finished_at=? WHERE id=?",
                    (now, now, row["id"]),
                )
                self._insert_event(conn, row["id"], "warning", "job_cancelled", "worker 中断前已请求取消，任务已终止")

            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status='queued'
                   OR (status='running' AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?)
                ORDER BY CASE WHEN status='running' THEN 0 ELSE 1 END, created_at ASC, id ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if row is None:
                return None
            was_interrupted = row["status"] == "running"
            conn.execute(
                """
                UPDATE jobs SET status='running', worker_id=?, lease_expires_at=?, updated_at=?,
                    started_at=COALESCE(started_at, ?),
                    resume_count=resume_count + ?
                WHERE id=?
                """,
                (
                    worker_id,
                    expires,
                    now,
                    now,
                    1 if was_interrupted else 0,
                    row["id"],
                ),
            )
            self._insert_event(
                conn,
                row["id"],
                "info",
                "job_reclaimed" if was_interrupted else "job_started",
                "worker 租约过期，自动续跑未完成阶段" if was_interrupted else "worker 已领取任务",
                {"worker_id": worker_id},
            )
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
        return self._job_dict(row)

    def heartbeat(self, job_id: str, worker_id: str, lease_seconds: float = 30.0) -> bool:
        now = _utcnow()
        with self._write() as conn:
            cur = conn.execute(
                """
                UPDATE jobs SET lease_expires_at=?, updated_at=?
                WHERE id=? AND status='running' AND worker_id=?
                """,
                (
                    _iso(now + timedelta(seconds=max(1.0, float(lease_seconds)))),
                    _iso(now),
                    job_id,
                    worker_id,
                ),
            )
            return cur.rowcount == 1

    def is_cancel_requested(self, job_id: str) -> bool:
        conn = self._read()
        try:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFound(f"任务不存在：{job_id}")
            return bool(row["cancel_requested"])
        finally:
            conn.close()

    def finish_job(
        self,
        job_id: str,
        status: str,
        *,
        worker_id: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"非法终态：{status}")
        now = _iso()
        with self._write() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFound(f"任务不存在：{job_id}")
            if worker_id is not None and row["worker_id"] not in (None, worker_id):
                raise StudioError("租约不属于当前 worker")
            conn.execute(
                """
                UPDATE jobs SET status=?, error=?, result_json=?, updated_at=?, finished_at=?,
                    lease_expires_at=NULL, worker_id=NULL
                WHERE id=?
                """,
                (
                    status,
                    _safe_error(error) if error else None,
                    json.dumps(result, ensure_ascii=False, separators=(",", ":")) if result is not None else None,
                    now,
                    now,
                    job_id,
                ),
            )
            self._insert_event(
                conn,
                job_id,
                "info" if status == "succeeded" else "warning",
                "job_" + status,
                {
                    "succeeded": "任务完成",
                    "failed": "任务失败，已保留检查点",
                    "cancelled": "任务已取消",
                    "budget_exhausted": "预算保护已触发，任务暂停并保留已有结果",
                }[status],
                {"error": error} if error else None,
            )
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._job_dict(row)

    # ----------------------------------------------------------------- items
    def save_item(
        self,
        job_id: str,
        item_key: str,
        stage: str,
        result: dict[str, Any],
        *,
        status: str = "completed",
    ) -> None:
        if status not in {"completed", "failed", "pending"}:
            raise ValueError("item status 不合法")
        now = _iso()
        with self._write() as conn:
            conn.execute(
                """
                INSERT INTO job_items(job_id, item_key, stage, status, result_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, item_key, stage) DO UPDATE SET
                    status=excluded.status, result_json=excluded.result_json, updated_at=excluded.updated_at
                """,
                (
                    job_id,
                    item_key,
                    stage,
                    status,
                    json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                    now,
                ),
            )
            if status == "completed":
                done = conn.execute(
                    "SELECT COUNT(DISTINCT item_key) AS n FROM job_items WHERE job_id=? AND status='completed'",
                    (job_id,),
                ).fetchone()["n"]
                conn.execute(
                    "UPDATE jobs SET progress_completed=?, updated_at=? WHERE id=?",
                    (int(done), now, job_id),
                )
            elif status == "pending":
                done = conn.execute(
                    "SELECT COUNT(DISTINCT item_key) AS n FROM job_items WHERE job_id=? AND status='completed'",
                    (job_id,),
                ).fetchone()["n"]
                conn.execute(
                    "UPDATE jobs SET progress_completed=?, updated_at=? WHERE id=?",
                    (int(done), now, job_id),
                )

    def get_item(self, job_id: str, item_key: str, stage: str) -> dict[str, Any] | None:
        conn = self._read()
        try:
            row = conn.execute(
                "SELECT * FROM job_items WHERE job_id=? AND item_key=? AND stage=?",
                (job_id, item_key, stage),
            ).fetchone()
            if row is None or row["status"] == "pending":
                return None
            value = _decode(row["result_json"], {})
            value["_item_status"] = row["status"]
            return value
        finally:
            conn.close()

    def list_items(
        self,
        job_id: str,
        *,
        stage: str | None = None,
        status: str | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        conn = self._read()
        try:
            sql = "SELECT * FROM job_items WHERE job_id=?"
            args: list[Any] = [job_id]
            if stage is not None:
                sql += " AND stage=?"
                args.append(stage)
            if status is not None:
                sql += " AND status=?"
                args.append(status)
            sql += " ORDER BY item_key ASC, stage ASC LIMIT ?"
            args.append(max(1, min(int(limit), 2000)))
            rows = conn.execute(sql, args).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                value = _decode(row["result_json"], {})
                out.append(
                    {
                        "item_key": row["item_key"],
                        "stage": row["stage"],
                        "status": row["status"],
                        "updated_at": row["updated_at"],
                        "result": value,
                    }
                )
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------ budget
    def reserve_attempt(self, job_id: str, stage: str, worst_tokens: int) -> int:
        """Atomically reserve one real network attempt and a conservative token amount."""
        worst_tokens = max(0, int(worst_tokens))
        now = _iso()
        with self._write() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFound(f"任务不存在：{job_id}")
            if row["cancel_requested"]:
                raise JobCancelled("任务已请求取消")
            if row["status"] != "running":
                raise StudioError(f"任务状态为 {row['status']}，不能发起模型调用")
            calls = int(
                conn.execute("SELECT COUNT(*) AS n FROM usage_ledger WHERE job_id=?", (job_id,)).fetchone()["n"]
            )
            if calls + 1 > int(row["max_network_calls"]):
                raise BudgetExceeded(
                    "network_calls",
                    f"网络调用预算不足：已发起/预留 {calls} 次，上限 {row['max_network_calls']} 次",
                )
            committed = int(
                conn.execute(
                    """
                    SELECT COALESCE(SUM(CASE WHEN status='settled'
                        THEN COALESCE(actual_prompt_tokens,0)+COALESCE(actual_completion_tokens,0)
                        ELSE reserved_tokens END),0) AS n
                    FROM usage_ledger WHERE job_id=?
                    """,
                    (job_id,),
                ).fetchone()["n"]
            )
            if committed + worst_tokens > int(row["max_total_tokens"]):
                raise BudgetExceeded(
                    "total_tokens",
                    f"token预算不足：已占用/结算 {committed}，本次预留 {worst_tokens}，上限 {row['max_total_tokens']}",
                )
            cur = conn.execute(
                """
                INSERT INTO usage_ledger(job_id, stage, status, reserved_tokens, created_at, updated_at)
                VALUES (?, ?, 'reserved', ?, ?, ?)
                """,
                (job_id, stage, worst_tokens, now, now),
            )
            return int(cur.lastrowid)

    def settle_attempt(
        self,
        reservation_id: int,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost: float = 0.0,
    ) -> None:
        now = _iso()
        with self._write() as conn:
            cur = conn.execute(
                """
                UPDATE usage_ledger SET status='settled', actual_prompt_tokens=?,
                    actual_completion_tokens=?, actual_cost=?, updated_at=?
                WHERE id=? AND status='reserved'
                """,
                (
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
                    max(0.0, float(estimated_cost)),
                    now,
                    reservation_id,
                ),
            )
            if cur.rowcount != 1:
                raise StudioError("预算预留记录不存在或已结算")

    def fail_attempt(self, reservation_id: int, error: str) -> None:
        """Keep the conservative token reservation: failed calls may still be billed."""
        with self._write() as conn:
            conn.execute(
                "UPDATE usage_ledger SET status='failed_unknown', error=?, updated_at=? WHERE id=? AND status='reserved'",
                (_safe_error(error, 400), _iso(), reservation_id),
            )

    def usage(self, job_id: str) -> dict[str, Any]:
        conn = self._read()
        try:
            row = conn.execute(
                """
                SELECT
                  COUNT(*) AS attempts,
                  SUM(CASE WHEN status='settled' THEN 1 ELSE 0 END) AS settled_attempts,
                  SUM(CASE WHEN status='reserved' THEN 1 ELSE 0 END) AS open_attempts,
                  SUM(CASE WHEN status='failed_unknown' THEN 1 ELSE 0 END) AS failed_unknown_attempts,
                  COALESCE(SUM(CASE WHEN status='settled' THEN actual_prompt_tokens ELSE 0 END),0) AS prompt_tokens,
                  COALESCE(SUM(CASE WHEN status='settled' THEN actual_completion_tokens ELSE 0 END),0) AS completion_tokens,
                  COALESCE(SUM(CASE WHEN status='settled' THEN actual_cost ELSE 0 END),0.0) AS estimated_cost,
                  COALESCE(SUM(CASE WHEN status='settled'
                      THEN COALESCE(actual_prompt_tokens,0)+COALESCE(actual_completion_tokens,0)
                      ELSE reserved_tokens END),0) AS committed_tokens
                FROM usage_ledger WHERE job_id=?
                """,
                (job_id,),
            ).fetchone()
            out = dict(row)
        finally:
            conn.close()
        out["prompt_tokens"] = int(out.get("prompt_tokens") or 0)
        out["completion_tokens"] = int(out.get("completion_tokens") or 0)
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
        out["committed_tokens"] = int(out.get("committed_tokens") or 0)
        out["attempts"] = int(out.get("attempts") or 0)
        for key in ("settled_attempts", "open_attempts", "failed_unknown_attempts"):
            out[key] = int(out.get(key) or 0)
        out["estimated_cost"] = float(out.get("estimated_cost") or 0.0)
        out["pricing_configured"] = out["estimated_cost"] > 0
        return out

    def usage_entries(self, job_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        conn = self._read()
        try:
            rows = conn.execute(
                "SELECT * FROM usage_ledger WHERE job_id=? ORDER BY id ASC LIMIT ?",
                (job_id, max(1, min(int(limit), 5000))),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------- gate
    def get_gate(self, default_config: dict[str, Any]) -> dict[str, Any]:
        conn = self._read()
        try:
            row = conn.execute(
                "SELECT * FROM gate_profiles ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return {"config": default_config, "version": 0, "updated_at": None, "source": "file"}
            return {
                "config": _decode(row["config_json"], {}),
                "version": int(row["version"]),
                "updated_at": row["created_at"],
                "note": row["note"],
                "source": "override",
            }
        finally:
            conn.close()

    def save_gate(
        self, config: dict[str, Any], expected_version: int, note: str = ""
    ) -> dict[str, Any]:
        now = _iso()
        with self._write() as conn:
            latest = conn.execute(
                "SELECT COALESCE(MAX(version),0) AS version FROM gate_profiles"
            ).fetchone()["version"]
            if int(latest) != int(expected_version):
                raise GateConflict(f"门禁配置已更新：当前版本 {latest}，提交基于版本 {expected_version}")
            version = int(latest) + 1
            conn.execute(
                "INSERT INTO gate_profiles(version, config_json, note, created_at) VALUES (?,?,?,?)",
                (
                    version,
                    json.dumps(config, ensure_ascii=False, separators=(",", ":")),
                    note[:200],
                    now,
                ),
            )
            return {
                "config": config,
                "version": version,
                "updated_at": now,
                "note": note[:200],
                "source": "override",
            }

    def gate_history(self, limit: int = 20) -> list[dict[str, Any]]:
        conn = self._read()
        try:
            rows = conn.execute(
                "SELECT * FROM gate_profiles ORDER BY version DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
            return [
                {
                    "version": int(row["version"]),
                    "config": _decode(row["config_json"], {}),
                    "note": row["note"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
        finally:
            conn.close()
