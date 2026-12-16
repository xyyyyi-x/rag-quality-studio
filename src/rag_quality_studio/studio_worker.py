"""Background worker for persistent RAG Quality Studio jobs."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable

from .config import Settings, get_settings, redact
from .multihop_e2e import BudgetedLLM, run_multihop_e2e
from .studio_store import BudgetExceeded, JobCancelled, StudioStore

logger = logging.getLogger(__name__)

Executor = Callable[[dict[str, Any], StudioStore, str], dict[str, Any]]


def default_executor(
    job: dict[str, Any],
    store: StudioStore,
    worker_id: str,
    *,
    settings: Settings | None = None,
    llm: BudgetedLLM | None = None,
) -> dict[str, Any]:
    kind = job["kind"]
    if kind == "multihop_e2e":
        return run_multihop_e2e(job["id"], store, settings=settings, llm=llm)
    raise ValueError(f"不支持的任务类型：{kind}")


class JobWorker:
    """Poll SQLite, claim a lease, execute, commit terminal status.

    A tiny heartbeat thread renews the lease during blocking model calls. If the
    process dies, the lease expires and another worker claims only unfinished
    items from the same job.
    """

    def __init__(
        self,
        store: StudioStore,
        *,
        worker_id: str | None = None,
        lease_seconds: float = 30.0,
        executor: Executor | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.lease_seconds = max(1.0, float(lease_seconds))
        self.executor = executor
        self.settings = settings

    def _call_executor(self, job_id: str) -> dict[str, Any]:
        if self.executor is not None:
            return self.executor(job_id, self.store, self.worker_id)
        return default_executor(
            self.store.get_job(job_id),
            self.store,
            self.worker_id,
            settings=self.settings,
        )

    def _run_claimed(self, job: dict[str, Any]) -> dict[str, Any]:
        job_id = job["id"]
        stop = threading.Event()
        beat_lock = threading.Lock()

        def heartbeat_loop() -> None:
            interval = max(0.2, self.lease_seconds / 3.0)
            while not stop.wait(interval):
                try:
                    ok = self.store.heartbeat(job_id, self.worker_id, self.lease_seconds)
                    if not ok:
                        return
                except Exception:  # a failed heartbeat will surface as lost lease
                    logger.debug("heartbeat failed for %s", job_id, exc_info=True)

        thread = threading.Thread(
            target=heartbeat_loop,
            name=f"rqs-heartbeat-{job_id[:12]}",
            daemon=True,
        )
        thread.start()
        try:
            result = self._call_executor(job_id)
            if self.store.is_cancel_requested(job_id):
                return self.store.finish_job(
                    job_id,
                    "cancelled",
                    worker_id=self.worker_id,
                    result=(
                        {k: result[k] for k in ("schema_version", "protocol", "run_metadata", "summary") if k in result}
                        if isinstance(result, dict)
                        else None
                    ),
                )
            summary_result = (
                {k: result[k] for k in ("schema_version", "protocol", "run_metadata", "summary") if k in result}
                if isinstance(result, dict)
                else {"value": str(result)[:500]}
            )
            return self.store.finish_job(
                job_id,
                "succeeded",
                worker_id=self.worker_id,
                result=summary_result,
            )
        except JobCancelled as exc:
            return self.store.finish_job(job_id, "cancelled", worker_id=self.worker_id, error=str(exc))
        except BudgetExceeded as exc:
            return self.store.finish_job(
                job_id,
                "budget_exhausted",
                worker_id=self.worker_id,
                error=str(exc),
                result={"budget_exceeded": exc.kind},
            )
        except Exception as exc:
            settings = self.settings or get_settings()
            safe = redact(f"{type(exc).__name__}: {exc}", settings)[:800]
            logger.warning("job %s failed: %s", job_id, safe)
            return self.store.finish_job(job_id, "failed", worker_id=self.worker_id, error=safe)
        finally:
            stop.set()
            thread.join(timeout=1.0)

    def run_once(self) -> dict[str, Any] | None:
        job = self.store.claim_next(self.worker_id, self.lease_seconds)
        if job is None:
            return None
        return self._run_claimed(job)

    def run_forever(self, stop_event: threading.Event, *, poll_seconds: float = 0.4) -> None:
        while not stop_event.is_set():
            did_work = self.run_once()
            if did_work is None:
                stop_event.wait(max(0.05, poll_seconds))


def start_background_worker(
    store: StudioStore,
    *,
    lease_seconds: float = 30.0,
    executor: Executor | None = None,
    settings: Settings | None = None,
    poll_seconds: float = 0.4,
) -> tuple[threading.Thread, threading.Event, JobWorker]:
    stop_event = threading.Event()
    worker = JobWorker(store, lease_seconds=lease_seconds, executor=executor, settings=settings)
    thread = threading.Thread(
        target=worker.run_forever,
        args=(stop_event,),
        kwargs={"poll_seconds": poll_seconds},
        name=f"rqs-{worker.worker_id}",
        daemon=True,
    )
    thread.start()
    return thread, stop_event, worker


def run_worker_until_empty(store: StudioStore, *, lease_seconds: float = 30.0, executor: Executor | None = None) -> int:
    worker = JobWorker(store, lease_seconds=lease_seconds, executor=executor)
    count = 0
    while worker.run_once() is not None:
        count += 1
    return count
