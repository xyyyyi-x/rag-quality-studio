from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from rag_quality_studio.config import Settings
from rag_quality_studio.multihop_e2e import JUDGE_SYSTEM, BudgetedLLM, RawCall, run_multihop_e2e
from rag_quality_studio.webapp import create_app


def _offline(tmp_path) -> Settings:
    return Settings(root=tmp_path, offline=True, model="deepseek-flash", judge_model="", cache_dir=tmp_path / "cache")


def _fake_transport(messages, *, model, temperature, max_tokens, json_mode, timeout):
    if messages[0]["content"] == JUDGE_SYSTEM:
        user = json.loads(messages[1]["content"])
        return RawCall(json.dumps({"answer_correct": True, "claims_supported": [True] * len(user["candidate_claims"]), "rationale": "fake judge"}), "fake-judge", 80, 20)
    if "first letter of the Asian country" in messages[1]["content"]:
        return RawCall(json.dumps({"answer": "Insufficient information.", "refused": True, "claims": []}), "fake-gen", 100, 15, finish_reason="stop")
    return RawCall(json.dumps({"answer": "Sam Bankman-Fried", "refused": False, "claims": [{"text": "The described person is Sam Bankman-Fried.", "passage_ids": ["P1"]}]}), "fake-gen", 120, 25, finish_reason="stop")


def _executor(tmp_path):
    settings = _offline(tmp_path)

    def run(job_id, store, worker_id):
        llm = BudgetedLLM(settings, store, job_id, transport=_fake_transport)
        return run_multihop_e2e(job_id, store, settings=settings, llm=llm)

    return run


def test_studio_page_is_self_contained_and_has_interaction_controls(tmp_path):
    app = create_app(reports_dir=tmp_path / "reports", root=tmp_path, db_path=tmp_path / "db.sqlite")
    with TestClient(app) as client:
        r = client.get("/studio")
        assert r.status_code == 200
        html = r.text
        for marker in ('id="job-form"', 'id="job-scope"', 'id="jobs-body"', 'id="detail-panel"', 'id="trace-drawer"', 'id="gate-form"', 'id="export-actions"'):
            assert marker in html
        # HTML number inputs validate against min + n*step; the former step=1000
        # with min=1 rejected every default budget in real Chromium.
        assert 'id="job-max-tokens" type="number" min="1" max="2000000" step="1"' in html
        assert '.stack .gate-grid { grid-template-columns: 1fr' in html
        assert "http://" not in html and "https://" not in html  # no external CDN/assets
        assert "InnerHTML" not in html and "fetch(" in html
        assert "Content-Security-Policy" in r.headers


def test_studio_real_background_worker_flow_cancel_resume_and_exports(tmp_path):
    db = tmp_path / "studio.sqlite"
    app = create_app(
        reports_dir=tmp_path / "reports", root=tmp_path, db_path=db,
        start_worker=True, worker_lease_seconds=5, worker_executor=_executor(tmp_path),
    )
    with TestClient(app) as client:
        # Invalid payloads never enqueue a paid job.
        assert client.post("/api/studio/jobs", json={"kind": "bad"}).status_code == 422
        assert client.post("/api/studio/jobs", json={"scope": "ids", "ids": ["bad id"]}).status_code == 422
        assert client.post("/api/studio/jobs", json={"scope": "e2e_160", "max_network_calls": 401}).status_code == 422
        assert client.post("/api/studio/jobs", json={"scope": "smoke_4", "min_call_interval_seconds": 6}).status_code == 422
        payload = {
            "kind": "multihop_e2e", "scope": "ids", "ids": ["MH-Q0115", "MH-Q0516"],
            "max_network_calls": 12, "max_total_tokens": 500000, "idempotency_key": "api-flow-test",
        }
        created = client.post("/api/studio/jobs", json=payload)
        assert created.status_code == 201, created.text
        job = created.json()
        again = client.post("/api/studio/jobs", json=payload).json()
        assert again["id"] == job["id"]
        job_id = job["id"]
        deadline = time.time() + 8
        detail = {}
        while time.time() < deadline:
            detail = client.get(f"/api/studio/jobs/{job_id}").json()
            if detail["job"]["status"] in {"succeeded", "failed", "budget_exhausted", "cancelled"}:
                break
            time.sleep(0.1)
        assert detail["job"]["status"] == "succeeded", detail
        assert detail["job"]["result"]["summary"]["sample"]["total"] == 2
        assert detail["job"]["usage"]["attempts"] == 3
        assert len(detail["events"]) >= 4
        items = client.get(f"/api/studio/jobs/{job_id}/items").json()["items"]
        assert len(items) == 3 and sum(1 for x in items if x["stage"] == "judged") == 1

        exported = client.get(f"/api/studio/jobs/{job_id}/export?format=json")
        assert exported.status_code == 200 and "attachment" in exported.headers["content-disposition"]
        report = exported.json()
        assert len(report["results"]) == 2 and report["summary"]["judge"]["invoked"] == 1
        csv_resp = client.get(f"/api/studio/jobs/{job_id}/export?format=csv")
        assert csv_resp.status_code == 200 and "MH-Q0516" in csv_resp.text and "judge_rationale" in csv_resp.text
        md_resp = client.get(f"/api/studio/jobs/{job_id}/export?format=markdown")
        assert md_resp.status_code == 200 and "MultiHop-RAG 真实 RAG 端到端评测" in md_resp.text
        assert client.get("/api/studio/jobs/job-not-a-real-id").status_code == 404
        assert client.get(f"/api/studio/jobs/{job_id}/export?format=xlsx").status_code == 422

    # Cancel/resume semantics through the HTTP API after the worker has stopped.
    manual = create_app(reports_dir=tmp_path / "reports", root=tmp_path, db_path=db)
    with TestClient(manual) as no_worker:
        queued = no_worker.post("/api/studio/jobs", json={"scope": "smoke_4", "max_network_calls": 24, "max_total_tokens": 120000}).json()
        cancelled = no_worker.post(f"/api/studio/jobs/{queued['id']}/cancel").json()
        assert cancelled["status"] == "cancelled"
        resumed = no_worker.post(f"/api/studio/jobs/{queued['id']}/resume").json()
        assert resumed["status"] == "queued"
        assert no_worker.post(f"/api/studio/jobs/{queued['id']}/resume").status_code == 409


def test_gate_api_validates_optimistic_lock_and_changes_future_gate(tmp_path):
    app = create_app(db_path=tmp_path / "gate.sqlite")
    with TestClient(app) as client:
        got = client.get("/api/studio/gate")
        assert got.status_code == 200
        current = got.json()
        assert current["version"] == 0 and current["source"] == "file"
        config = current["config"]
        original_refusal = config["absolute_min"]["refusal_correctness"]
        # Make the absolute schema floor 1.0, still a valid threshold.
        config["absolute_min"]["schema_validity"] = 1.0
        saved = client.put("/api/studio/gate", json={"config": config, "expected_version": 0, "note": "test"}).json()
        assert saved["version"] == 1 and saved["source"] == "override"
        assert client.get("/api/studio/gate").json()["version"] == 1
        stale = client.put("/api/studio/gate", json={"config": config, "expected_version": 0})
        assert stale.status_code == 409
        assert config["absolute_min"]["refusal_correctness"] == original_refusal
        history = client.get("/api/studio/gate/history").json()["history"]
        assert len(history) == 1 and history[0]["note"] == "test"
        # Reject unknown keys, wrong types, out-of-range values and booleans.
        for bad in (
            {"absolute_min": {"unknown_metric": 0.5}, "max_drop_vs_baseline": {}},
            {"absolute_min": {"schema_validity": 1.5}, "max_drop_vs_baseline": {}},
            {"absolute_min": {"schema_validity": True}, "max_drop_vs_baseline": {}},
            {"absolute_min": {}, "max_drop_vs_baseline": {}},
            {"absolute_min": {"schema_validity": 0.5}, "max_drop_vs_baseline": {}, "unexpected": 1},
        ):
            assert client.put("/api/studio/gate", json={"config": bad, "expected_version": 1}).status_code == 422
        # Gate computations now use the stored override, and original run JSON is untouched.
        gate = client.get("/api/gate").json()
        assert gate["config"]["absolute_min"]["schema_validity"] == 1.0
        assert gate["config"]["absolute_min"]["refusal_correctness"] == original_refusal
