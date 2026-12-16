from __future__ import annotations

import sqlite3

import pytest

from rag_quality_studio.studio_store import (
    BudgetExceeded,
    GateConflict,
    JobCancelled,
    StudioError,
    StudioStore,
)


def make_job(store, **overrides):
    kwargs = dict(kind="multihop_e2e", params={"scope": "smoke_4"}, max_network_calls=3, max_total_tokens=1000)
    kwargs.update(overrides)
    return store.create_job(**kwargs)


def test_create_idempotent_claim_and_finish(tmp_path):
    store = StudioStore(tmp_path / "studio.sqlite")
    a = make_job(store, idempotency_key="same-key", total_items=4)
    b = make_job(store, idempotency_key="same-key", max_network_calls=99)
    assert a["id"] == b["id"]
    assert b["max_network_calls"] == 3
    assert a["status"] == "queued"
    assert store.claim_next("w1", lease_seconds=5)["id"] == a["id"]
    assert store.claim_next("w2") is None  # live lease is not stolen
    done = store.finish_job(a["id"], "succeeded", worker_id="w1", result={"ok": True})
    assert done["status"] == "succeeded" and done["result"] == {"ok": True}
    assert len(store.list_events(a["id"])) >= 2


def test_budget_reservation_settle_and_failure_are_conservative(tmp_path):
    store = StudioStore(tmp_path / "studio.sqlite")
    job = make_job(store, max_network_calls=2, max_total_tokens=1000)
    store.claim_next("w1")
    r1 = store.reserve_attempt(job["id"], "generate", 600)
    with pytest.raises(BudgetExceeded) as e:
        store.reserve_attempt(job["id"], "generate", 500)  # 600 reserved + 500 > 1000
    assert e.value.kind == "total_tokens"
    store.settle_attempt(r1, prompt_tokens=200, completion_tokens=50, estimated_cost=0.0)
    r2 = store.reserve_attempt(job["id"], "judge", 300)
    store.fail_attempt(r2, "timeout: secret-free")
    with pytest.raises(BudgetExceeded) as e:
        store.reserve_attempt(job["id"], "judge", 1)
    assert e.value.kind == "network_calls"
    usage = store.usage(job["id"])
    assert usage["attempts"] == 2 and usage["settled_attempts"] == 1 and usage["failed_unknown_attempts"] == 1
    assert usage["total_tokens"] == 250
    assert usage["committed_tokens"] == 250 + 300  # failed attempt keeps its reservation


def test_cancel_and_resume_only_retry_unfinished_items(tmp_path):
    store = StudioStore(tmp_path / "studio.sqlite")
    queued = make_job(store)
    assert store.request_cancel(queued["id"])["status"] == "cancelled"
    assert store.claim_next("w1") is None
    store.resume_job(queued["id"])
    running = store.claim_next("w1")
    assert running["id"] == queued["id"]
    store.save_item(running["id"], "A", "generated", {"v": 1})
    store.save_item(running["id"], "B", "generated", {"v": 2}, status="failed")
    store.save_item(running["id"], "A", "judged", {"j": 1})
    store.request_cancel(running["id"])
    with pytest.raises(JobCancelled):
        store.reserve_attempt(running["id"], "generate", 10)
    store.finish_job(running["id"], "cancelled", worker_id="w1")
    store.resume_job(running["id"])
    assert store.get_item(running["id"], "A", "generated")["v"] == 1
    assert store.get_item(running["id"], "A", "judged")["j"] == 1
    assert store.get_item(running["id"], "B", "generated") is None  # failed reset to pending
    reclaimed = store.claim_next("w2")
    # Once for the cancelled-queued resume and once for this manual resume.
    assert reclaimed["id"] == running["id"] and reclaimed["resume_count"] == 2
    assert store.heartbeat(reclaimed["id"], "w2", 5)
    assert not store.heartbeat(reclaimed["id"], "wrong-worker", 5)


def test_expired_lease_is_reclaimed_and_stale_worker_cannot_finish(tmp_path):
    store = StudioStore(tmp_path / "studio.sqlite")
    job = make_job(store)
    first = store.claim_next("dead-worker", lease_seconds=5)
    assert first["id"] == job["id"]
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE jobs SET lease_expires_at='2000-01-01T00:00:00.000+00:00' WHERE id=?", (job["id"],))
    second = store.claim_next("new-worker", lease_seconds=5)
    assert second["id"] == job["id"] and second["resume_count"] == 1
    with pytest.raises(StudioError):
        store.finish_job(job["id"], "failed", worker_id="dead-worker")
    # A cancelled task whose worker died is not re-run.
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE jobs SET cancel_requested=1, lease_expires_at='2000-01-01T00:00:00.000+00:00' WHERE id=?", (job["id"],))
    assert store.claim_next("third-worker") is None
    assert store.get_job(job["id"])["status"] == "cancelled"


def test_gate_profiles_versioned_with_optimistic_lock(tmp_path):
    store = StudioStore(tmp_path / "studio.sqlite")
    default = {"absolute_min": {"a": 0.8}, "max_drop_vs_baseline": {"a": 0.05}}
    assert store.get_gate(default)["version"] == 0
    first = store.save_gate({"absolute_min": {"a": 0.9}, "max_drop_vs_baseline": {"a": 0.05}}, 0, "first")
    assert first["version"] == 1
    with pytest.raises(GateConflict):
        store.save_gate({"absolute_min": {"a": 0.7}, "max_drop_vs_baseline": {"a": 0.05}}, 0, "stale")
    second = store.save_gate({"absolute_min": {"a": 0.85}, "max_drop_vs_baseline": {"a": 0.03}}, 1, "second")
    assert second["version"] == 2
    current = store.get_gate(default)
    assert current["config"]["absolute_min"]["a"] == 0.85 and current["source"] == "override"
    assert [h["version"] for h in store.gate_history()] == [2, 1]
