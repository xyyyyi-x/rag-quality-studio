import json

from rag_quality_studio.gate import compare_runs, evaluate_gate, metric_mean
from rag_quality_studio.report import write_reports, case_issues


def _doc(name, custom_values, native_values, gate_note=""):
    custom = {k: {"mean": v, "n": 48, "passed": int(v * 48), "pass_rate_within_applicable": v} for k, v in custom_values.items()}
    native = {k: {"mean": v, "n": 48, "errors": 0, "passed": int(v * 48), "pass_rate": v} for k, v in native_values.items()}
    return {
        "run_metadata": {"version_name": name, "dataset_version": "synthetic", "dataset_cases": 60, "knowledge_docs": 12, "knowledge_chunks": 62, "model": "deepseek-flash", "judge_model": "deepseek-flash", "deepeval_version": "4.3.7", "pricing_configured": False, "generation_client_stats": {"network_calls": 60, "cache_hits": 0}, "judge_client_stats": {"network_calls": 10}},
        "summary": {"total": 60, "completed": 60, "errors": 0, "answerable_total": 48, "answerable_completed": 48, "unanswerable_total": 12, "unanswerable_completed": 12, "custom": custom, "native": native, "tokens": {"prompt": 1000, "completion": 500, "total": 1500}, "latency_ms_fresh_only": {"p50_wall": 100.0, "p95_wall": 200.0}, "cached_generations": 0, "estimated_cost_for_new_calls": 0.0},
        "results": [],
    }


GOOD_B = {"schema_validity": 1.0, "refusal_correctness": 0.9, "citation_validity": 0.9, "evidence_recall_at_k": 0.95, "evidence_mrr": 0.95, "expected_fact_coverage": 0.8}
GOOD_C = {"schema_validity": 1.0, "refusal_correctness": 0.95, "citation_validity": 1.0, "evidence_recall_at_k": 1.0, "evidence_mrr": 1.0, "expected_fact_coverage": 0.9}
NAT_B = {"faithfulness": 0.8, "answer_relevancy": 0.8, "contextual_precision": 0.8, "contextual_recall": 0.8}
NAT_C = {"faithfulness": 0.9, "answer_relevancy": 0.9, "contextual_precision": 0.8, "contextual_recall": 0.85}


def test_compare_and_gate_pass_case():
    b, c = _doc("baseline", GOOD_B, NAT_B), _doc("candidate", GOOD_C, NAT_C)
    comp = compare_runs(b, c)
    by = {m["key"]: m for m in comp["metrics"]}
    assert by["expected_fact_coverage"]["delta"] == 0.1
    assert by["faithfulness"]["baseline"] == 0.8
    gate = evaluate_gate(b, c)
    assert gate["gate_passed"] is True
    assert gate["checks_passed"] == gate["checks_total"]
    assert any(x["type"] == "max_drop_vs_baseline" for x in gate["checks"])


def test_gate_fails_on_absolute_and_regression():
    cvals = dict(GOOD_C)
    cvals["refusal_correctness"] = 0.8  # below absolute 0.90
    nvals = dict(NAT_C)
    nvals["faithfulness"] = 0.7  # below absolute .75 and drop .1 > .05
    gate = evaluate_gate(_doc("baseline", GOOD_B, NAT_B), _doc("candidate", cvals, nvals))
    assert gate["gate_passed"] is False
    failed = {x["key"] for x in gate["checks"] if not x["passed"]}
    assert {"refusal_correctness", "faithfulness"} <= failed


def test_gate_missing_required_metric_is_fail():
    b = _doc("baseline", GOOD_B, NAT_B)
    c = _doc("candidate", GOOD_C, {})  # no judge metrics
    gate = evaluate_gate(b, c)
    assert gate["gate_passed"] is False
    assert any(x["key"] == "faithfulness" and "缺失" in x["reason"] for x in gate["checks"])
    assert metric_mean(c, "nonexistent") is None


def test_case_issues_and_report_generation(tmp_path):
    r = {"id": "RAG-X", "error": None, "metrics": {"custom": {"citation_validity": {"score": 0.5, "threshold": 1.0, "reason": "bad citation"}}, "native": {"faithfulness": {"score": 0.4, "threshold": 0.75, "error": None}}}}
    issues = case_issues(r)
    assert any("引用有效性" in x for x in issues)
    assert any("Faithfulness" in x for x in issues)
    assert case_issues({"error": "network fail"}) == ["调用错误：network fail"]
    b, c = _doc("baseline", GOOD_B, NAT_B), _doc("candidate", GOOD_C, NAT_C)
    b["results"] = [{"id": "RAG-001", "question": "q1", "category": "test", "reference_answer": "r", "generation": {"answer": "bad", "citations": []}, "metrics": {"custom": {"citation_validity": {"score": 0, "threshold": 1, "reason": "x"}}, "native": {}}, "error": None}]
    c["results"] = [{"id": "RAG-001", "question": "q1", "category": "test", "reference_answer": "r", "generation": {"answer": "good", "citations": ["KB-001#s1"]}, "metrics": {"custom": {"citation_validity": {"score": 1, "threshold": 1, "reason": "ok"}}, "native": {}}, "error": None}]
    paths = write_reports(b, c, tmp_path)
    assert all(p.exists() for p in paths.values())
    md = paths["markdown"].read_text(encoding="utf-8")
    html = paths["html"].read_text(encoding="utf-8")
    assert "质量门禁" in md and "RAG-001" in md
    assert "GATE PASS" in html and "RAG Quality Studio" in html
    gate = json.loads(paths["gate"].read_text(encoding="utf-8"))
    assert gate["gate_passed"] is True
    comp = json.loads(paths["comparison"].read_text(encoding="utf-8"))
    assert len(comp["metrics"]) == 10
