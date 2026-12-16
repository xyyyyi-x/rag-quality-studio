import json

from rag_quality_studio.config import ROOT, load_run_config
from rag_quality_studio.evaluation import load_eval_cases, run_evaluation, summarize_results
from rag_quality_studio.llm import DeepSeekClient
from rag_quality_studio.model_under_test import build_messages

from conftest import make_settings


def _seed_response(client, settings, chunks, config, question, content):
    from rag_quality_studio.retrieval import build_retriever

    retriever = build_retriever(chunks, config)
    hits = retriever.retrieve(question, top_k=int(config["retrieval"]["top_k"]))
    messages = build_messages(question, hits, config)
    key = client.make_key(messages, settings.model, 0.0, int(config["generation"]["max_tokens"]), True)
    client.cache.set(key, {"content": content, "model": settings.model, "prompt_tokens": 123, "completion_tokens": 17})


def test_full_offline_mock_pipeline_no_api_key_call(tmp_path, chunks):
    settings = make_settings(tmp_path, offline=True)
    config = load_run_config("baseline")
    cases = {c["id"]: c for c in load_eval_cases()}
    client = DeepSeekClient(settings)
    _seed_response(client, settings, chunks, config, cases["RAG-002"]["question"], json.dumps({"answer": "一般职能岗位试用期为3个月；研发、产品、设计岗位试用期为6个月。", "citations": ["KB-001#s3"], "refused": False, "confidence": 0.95}, ensure_ascii=False))
    _seed_response(client, settings, chunks, config, cases["RAG-049"]["question"], json.dumps({"answer": "根据现有知识库无法确认该问题。", "citations": [], "refused": True, "confidence": 0.9}, ensure_ascii=False))
    doc = run_evaluation("baseline", with_native=False, case_ids=["RAG-002", "RAG-049"], settings=settings, output_dir=tmp_path / "out")
    s = doc["summary"]
    assert s["total"] == 2 and s["completed"] == 2 and s["errors"] == 0
    assert s["custom"]["schema_validity"]["mean"] == 1.0
    assert s["custom"]["refusal_correctness"]["mean"] == 1.0
    assert s["custom"]["citation_validity"]["mean"] == 1.0
    assert s["custom"]["expected_fact_coverage"]["mean"] == 1.0
    assert s["custom"]["evidence_recall_at_k"]["mean"] == 1.0
    assert s["tokens"]["prompt"] == 246 and s["tokens"]["completion"] == 34
    assert s["cached_generations"] == 2
    assert s["native"]["faithfulness"]["mean"] is None
    assert doc["run_metadata"]["native_metrics_enabled"] is False
    assert doc["run_metadata"]["deepeval_version"] == "4.3.7"
    saved = json.loads((tmp_path / "out" / "runs" / "baseline.json").read_text(encoding="utf-8"))
    assert saved["run_metadata"]["completed"] is True
    for r in doc["results"]:
        assert r["generation"]["llm_cached"] is True
        assert r["metrics"]["native"] == {}
        assert len(r["generation"]["raw_content"]) > 0


def test_summarize_empty_and_failed_rows():
    assert summarize_results([])["completed"] == 0
    rows = [{"answerable": True, "error": "boom", "generation": None, "metrics": {"custom": {}, "native": {}}}, {"answerable": False, "error": None, "generation": {"llm_cached": True}, "metrics": {"custom": {}, "native": {}}}]
    s = summarize_results(rows)
    assert s["completed"] == 1 and s["errors"] == 1
    assert s["custom"]["refusal_correctness"]["mean"] is None
    assert s["native"]["faithfulness"]["mean"] is None
