from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_quality_studio import __version__
from rag_quality_studio.gate import compare_runs, evaluate_gate
from rag_quality_studio.webapp import app as module_app
from rag_quality_studio.webapp import create_app


ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
RUNS_DIR = REPORTS_DIR / "runs"
REAL_RUN_NAMES = ("baseline", "candidate")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(reports_dir=REPORTS_DIR)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def real_docs() -> dict[str, dict]:
    return {name: _read_json(RUNS_DIR / f"{name}.json") for name in REAL_RUN_NAMES}


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    return {
        str(path.relative_to(root)): (
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def test_health_and_runs_scan_real_reports(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["read_only"] is True
    assert body["stats"] == {"available_runs": 2, "skipped_files": 0, "total_files": 2}

    listing = client.get("/api/runs")
    assert listing.status_code == 200
    payload = listing.json()
    assert payload["skipped"] == []
    runs = {item["name"]: item for item in payload["runs"]}
    assert set(runs) == set(REAL_RUN_NAMES)
    for name, run in runs.items():
        assert run["name"] == name
        assert run["version"] == "v1"
        assert run["finished"] is True
        assert run["completed"] == 60
        assert run["total"] == 60
        assert run["errors"] == 0
        assert run["model"] == "deepseek-flash"
        assert run["judge"] == "deepseek-flash"
        assert isinstance(run["created_at"], str) and run["created_at"]
        assert isinstance(run["elapsed"], (int, float)) and run["elapsed"] > 0
        assert run["answerable_total"] == 48
        assert run["unanswerable_total"] == 12
    assert runs["baseline"]["elapsed"] > runs["candidate"]["elapsed"]

    with TestClient(module_app) as default_client:
        assert default_client.get("/api/health").json()["status"] == "ok"


def test_run_detail_is_lightweight_and_has_scores(client):
    response = client.get("/api/runs/baseline")
    assert response.status_code == 200
    detail = response.json()
    assert detail["name"] == "baseline"
    assert detail["schema_version"] == "1.0"
    assert detail["run_metadata"]["config_version"] == "v1"
    assert detail["summary"]["completed"] == 60
    assert detail["case_count"] == 60
    assert detail["skipped_cases"] == 0
    assert len(detail["cases"]) == 60

    first = detail["cases"][0]
    assert {
        "id", "question", "answerable", "category", "passed", "issue_count", "scores",
    } <= set(first)
    assert first["id"] == "RAG-001"
    assert first["passed"] is True
    assert first["issue_count"] == 0
    assert first["scores"]["custom"]["schema_validity"] == 1.0
    assert "faithfulness" in first["scores"]["native"]
    # The list endpoint must stay lightweight; full evidence comes from the case endpoint.
    assert "generation" not in first
    assert "metrics" not in first
    assert "reference_answer" not in first

    cases = {item["id"]: item for item in detail["cases"]}
    assert cases["RAG-010"]["passed"] is False
    assert cases["RAG-010"]["issue_count"] > 0
    assert cases["RAG-010"]["scores"]["custom"]["refusal_correctness"] == 0.0
    assert cases["RAG-049"]["answerable"] is False
    assert cases["RAG-049"]["passed"] is False
    assert cases["RAG-049"]["scores"]["native"] == {}


def test_case_detail_returns_full_evidence(client):
    response = client.get("/api/runs/candidate/cases/RAG-010")
    assert response.status_code == 200
    detail = response.json()
    assert detail["id"] == "RAG-010"
    assert detail["run"] == "candidate"
    assert detail["answerable"] is True
    assert detail["passed"] is False
    assert detail["issue_count"] == len(detail["issues"]) > 0
    assert isinstance(detail["question"], str) and detail["question"]
    assert isinstance(detail["reference_answer"], str) and detail["reference_answer"]

    generation = detail["generation"]
    assert generation["answer"]
    assert generation["citations"]
    assert generation["refused"] is False
    assert len(generation["retrieved"]) == 2
    for chunk in generation["retrieved"]:
        assert chunk["chunk_id"]
        assert isinstance(chunk["score"], (int, float))
        assert isinstance(chunk["text"], str) and chunk["text"]

    metrics = detail["metrics"]
    assert set(metrics) == {"custom", "native"}
    assert metrics["custom"]["citation_validity"]["score"] == 1.0
    assert metrics["custom"]["citation_validity"]["reason"]
    assert set(metrics["native"]) == {
        "faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall",
    }
    for metric in metrics["native"].values():
        assert "reason" in metric and "error" in metric
        assert metric["reason"]
        assert metric["error"] is None
    assert metrics["native"]["answer_relevancy"]["score"] < 0.7
    assert metric_detail_score(detail, "native", "answer_relevancy") == pytest.approx(0.16666666666666666)

    unanswerable = client.get("/api/runs/baseline/cases/RAG-049")
    assert unanswerable.status_code == 200
    unanswerable = unanswerable.json()
    assert unanswerable["answerable"] is False
    assert unanswerable["passed"] is False
    assert unanswerable["metrics"]["native"] == {}
    assert unanswerable["metrics"]["custom"]["citation_validity"]["score"] == 0.0
    assert unanswerable["generation"]["refused"] is True
    assert any("引用有效性" in issue for issue in unanswerable["issues"])


def metric_detail_score(detail: dict, category: str, key: str):
    return detail["metrics"][category][key]["score"]


def test_invalid_names_ids_and_missing_resources(client):
    for path in (
        "/api/runs/bad.name",
        "/api/runs/bad%20name",
        "/api/runs/bad!name",
        "/api/runs/%2e%2e",
        "/api/runs/..%5Cconfigs",
    ):
        response = client.get(path)
        assert response.status_code == 400, path
        assert "不合法" in response.json()["detail"]

    for path in (
        "/api/runs/baseline%2F..%2Fconfigs",
        "/api/runs/baseline/cases/%2e%2e%2fconfigs",
        "/api/runs/..",
    ):
        assert client.get(path).status_code in {400, 404}

    for path in ("/api/runs/baseline/cases/bad.id", "/api/runs/baseline/cases/bad%20id", "/api/runs/baseline/cases/%2e%2e"):
        response = client.get(path)
        assert response.status_code == 400, path
        assert "不合法" in response.json()["detail"]

    missing_run = client.get("/api/runs/no-such-run")
    assert missing_run.status_code == 404
    assert "不存在" in missing_run.json()["detail"]
    missing_case = client.get("/api/runs/baseline/cases/RAG-999")
    assert missing_case.status_code == 404
    assert "不存在" in missing_case.json()["detail"]


def test_compare_and_gate_reuse_existing_kernels(client, real_docs):
    compare_response = client.get("/api/compare")
    assert compare_response.status_code == 200
    comparison = compare_response.json()
    assert comparison == json.loads(json.dumps(compare_runs(real_docs["baseline"], real_docs["candidate"]), ensure_ascii=False))
    assert comparison["schema_version"] == "1.0"
    assert {"baseline", "candidate", "baseline_summary", "candidate_summary", "metrics"} <= set(comparison)
    assert [metric["key"] for metric in comparison["metrics"][:6]] == [
        "schema_validity", "refusal_correctness", "citation_validity",
        "evidence_recall_at_k", "evidence_mrr", "expected_fact_coverage",
    ]
    assert len(comparison["metrics"]) == 10
    rows = {metric["key"]: metric for metric in comparison["metrics"]}
    fact = rows["expected_fact_coverage"]
    assert fact["category"] == "custom"
    assert fact["baseline"] == pytest.approx(0.979167)
    assert fact["candidate"] == 1.0
    assert fact["delta"] == pytest.approx(0.020833)
    assert fact["direction"] == "higher_is_better"
    assert rows["faithfulness"]["category"] == "native"
    assert rows["faithfulness"]["delta"] == pytest.approx(0.008333)

    gate_response = client.get("/api/gate?baseline=baseline&candidate=candidate")
    assert gate_response.status_code == 200
    gate = gate_response.json()
    assert gate == json.loads(json.dumps(evaluate_gate(real_docs["baseline"], real_docs["candidate"]), ensure_ascii=False))
    assert gate["gate_passed"] is True
    assert gate["checks_passed"] == gate["checks_total"] == 9
    assert {"schema_version", "gate_passed", "checks_passed", "checks_total", "config", "checks"} <= set(gate)
    assert {check["type"] for check in gate["checks"]} == {"absolute_min", "max_drop_vs_baseline"}
    for check in gate["checks"]:
        assert {"type", "key", "label", "threshold", "baseline", "candidate", "delta", "passed", "reason"} <= set(check)
        assert check["passed"] is True

    assert client.get("/api/compare?baseline=missing&candidate=candidate").status_code == 404
    assert client.get("/api/compare?baseline=baseline&candidate=missing").status_code == 404
    assert client.get("/api/compare?baseline=bad.name&candidate=candidate").status_code == 400
    assert client.get("/api/gate?baseline=missing&candidate=candidate").status_code == 404
    assert client.get("/api/gate?baseline=baseline&candidate=bad.name").status_code == 400


def test_bundle_combines_real_data_without_writing_files(client):
    before = _snapshot_tree(REPORTS_DIR)
    no_body = client.post("/api/comparison/bundle")
    assert no_body.status_code == 200
    defaults = no_body.json()
    assert defaults["baseline"]["name"] == "baseline"
    assert defaults["candidate"]["name"] == "candidate"
    assert defaults["theme"] == "light"

    response = client.post(
        "/api/comparison/bundle",
        json={"baseline": "baseline", "candidate": "candidate", "theme": "dark"},
    )
    assert response.status_code == 200
    bundle = response.json()
    assert bundle["theme"] == "dark"
    assert {
        "baseline", "candidate", "comparison", "gate", "runs", "skipped", "theme",
    } <= set(bundle)
    assert bundle["baseline"]["name"] == "baseline"
    assert bundle["candidate"]["name"] == "candidate"
    assert len(bundle["baseline"]["cases"]) == 60
    assert len(bundle["candidate"]["cases"]) == 60
    assert "generation" not in bundle["candidate"]["cases"][0]
    assert bundle["comparison"] == client.get("/api/compare").json()
    assert bundle["gate"] == client.get("/api/gate").json()
    assert {run["name"] for run in bundle["runs"]} == set(REAL_RUN_NAMES)
    assert bundle["skipped"] == []
    assert _snapshot_tree(REPORTS_DIR) == before

    assert client.post("/api/comparison/bundle", json={"baseline": "missing"}).status_code == 404
    assert client.post("/api/comparison/bundle", json={"candidate": "bad.name"}).status_code == 400
    assert client.post("/api/comparison/bundle", json={"theme": "x" * 100}).status_code == 422


def test_root_console_is_self_contained_and_has_required_controls(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "default-src 'self'" in response.headers["content-security-policy"]
    html = response.text
    assert "RAG Quality Studio" in html
    assert "Case Explorer" in html
    for marker in (
        'id="baseline-select"', 'id="candidate-select"', 'id="kpi-grid"',
        'id="metric-bars"', 'id="gate-checks"', 'id="case-search"',
        'id="case-list"', 'id="case-drawer"', 'id="drawer-body"',
        'data-filter="issues"', 'data-filter="unanswerable"', 'data-filter="answerable"',
        "仅问题", "仅不可回答", "仅可回答", "指标对比", "门禁检查",
    ):
        assert marker in html, marker
    assert "/api/comparison/bundle" in html
    assert "/api/runs/" in html and "/cases/" in html
    assert "fetch(" in html
    assert "innerHTML" not in html
    assert "不会运行评测" in html
    # No CDN, remote font, remote script, remote stylesheet or literal remote URL.
    assert "http://" not in html
    assert "https://" not in html
    assert "<script" in html and "<script src" not in html
    assert "<link" not in html
    assert "@import" not in html
    lower = html.lower()
    assert "cdn." not in lower and "unpkg" not in lower and "googleapis" not in lower and "jsdelivr" not in lower
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404


def test_corrupt_and_foreign_json_are_skipped_safely(tmp_path):
    reports = tmp_path / "reports"
    runs = reports / "runs"
    runs.mkdir(parents=True)
    shutil.copyfile(RUNS_DIR / "baseline.json", runs / "valid.json")
    (runs / "broken.json").write_text("{ not valid json", encoding="utf-8")
    (runs / "foreign.json").write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    (runs / "list.json").write_text("[]", encoding="utf-8")
    (runs / "nan.json").write_text(
        '{"schema_version":"1.0","run_metadata":{"version_name":"x"},"summary":{},"results":[],"bad":NaN}',
        encoding="utf-8",
    )
    (runs / "bad.name.json").write_text("{}", encoding="utf-8")

    with TestClient(create_app(reports_dir=reports)) as tmp_client:
        health = tmp_client.get("/api/health").json()
        assert health["stats"] == {"available_runs": 1, "skipped_files": 5, "total_files": 6}

        listing = tmp_client.get("/api/runs")
        assert listing.status_code == 200
        payload = listing.json()
        assert [run["name"] for run in payload["runs"]] == ["valid"]
        assert payload["runs"][0]["version_name"] == "baseline"
        assert len(payload["skipped"]) == 5
        assert {entry["reason"] for entry in payload["skipped"]} <= {
            "invalid_name", "invalid_json", "not_a_run", "not_a_file", "unreadable", "invalid_location",
        }
        assert str(tmp_path) not in listing.text

        assert tmp_client.get("/api/runs/valid").json()["case_count"] == 60
        assert tmp_client.get("/api/runs/valid/cases/RAG-010").status_code == 200
        for name in ("broken", "foreign", "list", "nan"):
            response = tmp_client.get(f"/api/runs/{name}")
            assert response.status_code == 422, name
            assert "损坏" in response.json()["detail"] or "不是本项目" in response.json()["detail"]
            assert "Expecting" not in response.text
        assert tmp_client.get("/api/runs/bad.name").status_code == 400
        assert tmp_client.get("/api/runs/missing").status_code == 404


def test_malformed_case_evidence_degrades_safely(tmp_path):
    reports = tmp_path / "reports"
    runs = reports / "runs"
    runs.mkdir(parents=True)
    doc = {
        "schema_version": "1.0",
        "run_metadata": {"version_name": "mini", "config_version": "v9", "completed": True},
        "summary": {"total": 3, "completed": 2, "errors": 1, "custom": "broken"},
        "results": [
            {
                "id": "OK-1", "question": "正常用例", "answerable": True, "category": "测试",
                "generation": {"answer": "ok"},
                "metrics": {"custom": {"schema_validity": {"score": 1.0, "threshold": 1.0, "reason": "ok"}}, "native": {}},
                "error": None,
            },
            {
                "id": "BAD-2", "question": "畸形指标", "answerable": True, "category": "测试",
                "generation": {"answer": "ok"},
                "metrics": {"custom": {"schema_validity": {"score": "not-a-number"}}, "native": "oops"},
                "error": None,
            },
            {
                "id": "ERR-3", "question": "调用失败", "answerable": False,
                "generation": None, "metrics": {"custom": {}, "native": {}}, "error": "network failed",
            },
            {"id": "bad.id", "question": "unsafe id", "generation": None, "metrics": {}},
            "not a dict",
        ],
    }
    (runs / "mini.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    with TestClient(create_app(reports_dir=reports)) as tmp_client:
        listing = tmp_client.get("/api/runs").json()
        assert listing["runs"][0]["name"] == "mini"
        detail = tmp_client.get("/api/runs/mini")
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["skipped_cases"] == 2
        assert [case["id"] for case in payload["cases"]] == ["OK-1", "BAD-2", "ERR-3"]
        cases = {case["id"]: case for case in payload["cases"]}
        assert cases["OK-1"]["passed"] is True
        assert cases["OK-1"]["issue_count"] == 0
        assert cases["BAD-2"]["passed"] is False
        assert cases["BAD-2"]["issue_count"] >= 1
        assert cases["ERR-3"]["passed"] is False

        bad_detail = tmp_client.get("/api/runs/mini/cases/BAD-2")
        assert bad_detail.status_code == 200
        assert bad_detail.json()["passed"] is False
        assert bad_detail.json()["issues"]
        assert tmp_client.get("/api/runs/mini/cases/bad.id").status_code == 400
        assert tmp_client.get("/api/runs/mini/cases/ERR-3").json()["issues"] == ["调用错误：network failed"]
        compare = tmp_client.get("/api/compare?baseline=mini&candidate=mini")
        assert compare.status_code == 422
        assert "无法计算对比" in compare.json()["detail"]
        bundle = tmp_client.post("/api/comparison/bundle", json={"baseline": "mini", "candidate": "mini"})
        assert bundle.status_code == 422


def test_root_parameter_locates_reports_and_custom_gate_config(tmp_path):
    project = tmp_path / "project"
    runs = project / "reports" / "runs"
    configs = project / "configs"
    runs.mkdir(parents=True)
    configs.mkdir(parents=True)
    for name in REAL_RUN_NAMES:
        shutil.copyfile(RUNS_DIR / f"{name}.json", runs / f"{name}.json")
    (configs / "gate.json").write_text(
        json.dumps({"absolute_min": {"schema_validity": 1.01}, "max_drop_vs_baseline": {}}),
        encoding="utf-8",
    )

    with TestClient(create_app(root=project)) as tmp_client:
        assert tmp_client.get("/api/health").json()["stats"]["available_runs"] == 2
        gate = tmp_client.get("/api/gate").json()
        assert gate["gate_passed"] is False
        assert gate["checks_total"] == 1
        check = gate["checks"][0]
        assert check["key"] == "schema_validity"
        assert check["threshold"] == 1.01
        assert check["passed"] is False
        assert "绝对下限" in check["reason"]
        bundle = tmp_client.post("/api/comparison/bundle", json={"theme": "dark"}).json()
        assert bundle["gate"]["gate_passed"] is False
