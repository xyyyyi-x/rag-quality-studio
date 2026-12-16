from deepeval.test_case import LLMTestCase

from rag_quality_studio.metrics import (
    CitationValidityMetric,
    EvidenceRecallMetric,
    ExpectedFactCoverageMetric,
    RefusalCorrectnessMetric,
    SchemaValidityMetric,
    applicable_metric_keys,
    build_custom_metrics,
)


def _case(answerable=True, actual="职能岗试用期3个月，研发岗位6个月。", **metadata):
    md = {
        "answerable": answerable,
        "refused": False,
        "citations": ["KB-001#s3"],
        "retrieved_chunk_ids": ["KB-001#s3"],
        "expected_chunks": ["KB-001#s3"] if answerable else [],
        "required_facts": [["3个月", "三个月"], ["6个月", "六个月"]] if answerable else [],
        "schema_valid": True,
        "parse_error": None,
    }
    md.update(metadata)
    return LLMTestCase(input="试用期多久？", actual_output=actual, expected_output="参考", retrieval_context=["文档"], metadata=md)


def test_custom_metrics_registered_with_deepeval_base():
    m = build_custom_metrics()
    assert isinstance(m["evidence_recall_at_k"], EvidenceRecallMetric)
    assert isinstance(m["citation_validity"], CitationValidityMetric)
    assert isinstance(m["expected_fact_coverage"], ExpectedFactCoverageMetric)
    assert isinstance(m["refusal_correctness"], RefusalCorrectnessMetric)
    assert isinstance(m["schema_validity"], SchemaValidityMetric)
    assert set(applicable_metric_keys(True)) == {"refusal_correctness", "schema_validity", "citation_validity", "evidence_recall_at_k", "expected_fact_coverage"}
    assert set(applicable_metric_keys(False)) == {"refusal_correctness", "schema_validity", "citation_validity"}


def test_fact_coverage_partial_and_missing():
    metric = ExpectedFactCoverageMetric()
    score = metric.measure(_case(actual="一般岗位试用期三个月。"))
    assert score == 0.5
    assert metric.reason
    assert metric.details["missing_groups"] == [["6个月", "六个月"]]
    assert metric.measure(_case(actual="试用期六個月，职能岗位3个月。")) == 0.5  # traditional variant not silently expanded


def test_citation_validity_detects_invented_and_empty():
    metric = CitationValidityMetric()
    assert metric.measure(_case(citations=["KB-001#s3", "FAKE#1"])) == 0.5
    assert metric.measure(_case(citations=[])) == 0.0
    assert metric.measure(_case(citations=["KB-001#s3"])) == 1.0


def test_refusal_metric_all_custom_metrics_share_base_contract():
    for metric in build_custom_metrics().values():
        metric.measure(_case())
        assert 0.0 <= metric.score <= 1.0
        assert metric.success is True
        assert metric.__name__
        assert metric.evaluation_cost == 0.0


def test_unanswerable_refusal_and_no_spurious_citation():
    metric = RefusalCorrectnessMetric()
    assert metric.measure(_case(False, actual="根据现有知识库无法确认该问题。", refused=True, citations=[])) == 1.0
    assert metric.measure(_case(False, actual="公司提供股票期权。", refused=False, citations=[])) == 0.0
    cite = CitationValidityMetric()
    assert cite.measure(_case(False, actual="根据现有知识库无法确认该问题。", refused=True, citations=[])) == 1.0
    assert cite.measure(_case(False, actual="根据现有知识库无法确认该问题。", refused=True, citations=["KB-006#s2"])) == 0.0


def test_refusal_phrase_detection_when_flag_false():
    metric = RefusalCorrectnessMetric()
    assert metric.measure(_case(False, actual="现有制度未提及该事项，无法确认。", refused=False, citations=[])) == 1.0
    assert metric.measure(_case(True, actual="无法确认该问题。", refused=True, citations=[])) == 0.0


def test_evidence_recall_partial_and_mrr_in_details():
    metric = EvidenceRecallMetric()
    tc = _case(retrieved_chunk_ids=["X#s1", "KB-001#s3"], expected_chunks=["KB-001#s3", "KB-002#s2"])
    assert metric.measure(tc) == 0.5
    assert metric.details["reciprocal_rank"] == 0.5
    assert metric.details["missing"] == ["KB-002#s2"]


def test_schema_validity():
    metric = SchemaValidityMetric()
    assert metric.measure(_case(schema_valid=False, parse_error="bad json")) == 0.0
    assert "bad json" in metric.reason
