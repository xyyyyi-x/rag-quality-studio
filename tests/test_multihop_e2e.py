from __future__ import annotations

import json
import time

import pytest

from rag_quality_studio.config import Settings
from rag_quality_studio.multihop_e2e import (
    BudgetedLLM,
    E2E_VARIANTS,
    JUDGE_SYSTEM,
    RawCall,
    RetryableLLMError,
    build_evidence_passages,
    build_generation_messages,
    build_judge_messages,
    check_citations,
    load_manifest,
    parse_generation,
    parse_judge,
    render_markdown,
    run_multihop_e2e,
    select_cases,
    summarize_e2e,
)
from rag_quality_studio.studio_store import BudgetExceeded, StudioStore
from rag_quality_studio.studio_worker import JobWorker


def offline_settings(tmp_path) -> Settings:
    return Settings(root=tmp_path, offline=True, model="deepseek-flash", judge_model="", cache_dir=tmp_path / "cache")


def test_frozen_scopes_are_balanced_and_dev_smoke_never_reads_test(tmp_path):
    manifest = load_manifest()
    cases = select_cases(scope="e2e_160")
    assert len(cases) == 160
    counts = {}
    for c in cases:
        counts[c["question_type"]] = counts.get(c["question_type"], 0) + 1
        assert manifest["queries"][c["id"]]["e2e_eval"] is True
        assert manifest["queries"][c["id"]]["split"] == "test"
    assert counts == {"comparison_query": 40, "inference_query": 40, "null_query": 40, "temporal_query": 40}
    assert len({c["id"] for c in cases}) == 160
    smoke = select_cases(scope="smoke_4")
    dev8 = select_cases(scope="dev_8")
    assert len(smoke) == 4 and len(dev8) == 8
    assert all(manifest["queries"][c["id"]]["split"] == "dev" for c in smoke + dev8)
    assert all(manifest["queries"][c["id"]]["e2e_eval"] is False for c in smoke + dev8)
    with pytest.raises(ValueError):
        select_cases(scope="ids", ids=["NOT-A-REAL-ID"])


def test_v11_variant_only_changes_output_budgets_and_is_labelled_exploratory(tmp_path):
    assert E2E_VARIANTS["v1"] == {"protocol": "grounded_multihop_v1", "generation_max_tokens": 1200, "judge_max_tokens": 1600}
    assert E2E_VARIANTS["v1.1"]["generation_max_tokens"] == 2400
    assert E2E_VARIANTS["v1.1"]["judge_max_tokens"] == 3200
    assert E2E_VARIANTS["v1.1"]["protocol"] != E2E_VARIANTS["v1"]["protocol"]
    with pytest.raises(ValueError):
        # Validation happens before create_job; invalid variant never gets a job id.
        from rag_quality_studio.studio_store import StudioStore
        from rag_quality_studio.multihop_e2e import create_e2e_job
        create_e2e_job(StudioStore(tmp_path / "invalid.sqlite"), scope="smoke_4", variant="v9")


def test_evidence_selection_uses_only_query_and_docs_and_generation_excludes_gold():
    texts = ["Apple opened a factory in Austin in 2022. The sky is blue.", "Bananas are yellow. Microsoft invested in a new data centre."]
    docs = {
        "D1": type("Doc", (), {"body": texts[0], "title": "Apple", "source": "s", "published_at": "2022", "url": "u1"})(),
        "D2": type("Doc", (), {"body": texts[1], "title": "Banana", "source": "s", "published_at": "2023", "url": "u2"})(),
    }
    passages = build_evidence_passages("When did Apple open its factory?", [("D1", 3.0), ("D2", 1.0)], docs)
    assert passages and passages[0]["doc_id"] == "D1" and "Apple opened a factory" in passages[0]["text"]
    assert all(p["doc_id"] != "D2" or "Microsoft" in p["text"] for p in passages)
    messages = build_generation_messages("Where did Apple open a factory?", passages)
    full = "\n".join(m["content"] for m in messages)
    assert "GOLD-FACT-SENTINEL" not in full and "GOLD-ANSWER-SENTINEL" not in full
    assert passages[0]["passage_id"] == "P1"


def test_parse_and_citation_rules_fail_closed():
    good, err = parse_generation(json.dumps({"answer": "Yes, because X.", "refused": False, "claims": [{"text": "X", "passage_ids": ["P1"]}]}))
    assert err is None and good["answer"].startswith("Yes")
    assert parse_generation('{"answer":1,"refused":false,"claims":[]}')[0] is None
    assert parse_generation('{"answer":"x","refused":"no","claims":[]}')[0] is None
    assert parse_generation('{"answer":"x","refused":false}')[1] is not None
    passages = [{"passage_id": "P1", "text": "evidence"}]
    assert check_citations(good, passages, True)["score"] == 1.0
    bad = {**good, "claims": [{"text": "X", "passage_ids": ["P9"]}]}
    assert check_citations(bad, passages, True)["score"] == 0.0
    refused = {"answer": "Insufficient information.", "refused": True, "claims": []}
    assert check_citations(refused, passages, False)["score"] == 1.0
    assert check_citations(refused, passages, True)["score"] == 0.0
    assert parse_judge('{"answer_correct":true,"claims_supported":[true],"rationale":"ok"}', 1)[0]["all_claims_supported"]
    assert parse_judge('{"answer_correct":true,"claims_supported":[],"rationale":"x"}', 1)[1] is not None


def test_summary_keeps_denominators_and_separates_metrics():
    def row(cid, qtype, answerable, gen, judge=None, gold=""):
        return {"id": cid, "question_type": qtype, "answerable": answerable, "gold_answer": gold, "generation": gen, "passages": [{"passage_id": "P1", "text": "x"}], **({"_judge": judge} if judge else {})}
    yes = {"answer": "Yes, supported.", "refused": False, "claims": [{"text": "a", "passage_ids": ["P1"]}]}
    no = {"answer": "No.", "refused": False, "claims": [{"text": "b", "passage_ids": ["P1"]}]}
    ref = {"answer": "Insufficient information.", "refused": True, "claims": []}
    inf = {"answer": "Alice", "refused": False, "claims": [{"text": "Alice is the person", "passage_ids": ["P1"]}]}
    rows = [
        row("n1", "null_query", False, ref, gold="Insufficient information."),
        row("c1", "comparison_query", True, yes, gold="yes"),
        row("c2", "comparison_query", True, no, gold="yes"),   # wrong label
        row("i1", "inference_query", True, inf, {"answer_correct": True, "claims_supported": [True], "rationale": "ok"}, gold="Alice"),
        row("i2", "inference_query", True, ref, gold="Alice"),    # false abstention, judgement not invoked
        row("i3", "inference_query", True, inf, {"answer_correct": True, "claims_supported": [False], "rationale": "not supported"}, gold="Alice"),
    ]
    summary = summarize_e2e(rows)
    null = summary["abstention"]["null_abstain_recall"]
    assert null["numerator"] == 1 and null["denominator"] == 1
    fa = summary["abstention"]["answerable_false_abstention"]
    assert fa["numerator"] == 1 and fa["denominator"] == 5
    assert summary["citation_validity_deterministic"]["numerator"] == 4 and summary["citation_validity_deterministic"]["denominator"] == 4
    grounded = summary["groundedness_llm_judged"]
    assert grounded["numerator"] == 1 and grounded["denominator"] == 2  # only evaluated non-refused answers
    assert summary["answer_correctness"]["closed_form_deterministic"]["numerator"] == 1
    assert summary["answer_correctness"]["closed_form_deterministic"]["denominator"] == 2
    # i3 has a correct final entity but one unsupported claim: the two metrics stay separate.
    assert summary["answer_correctness"]["open_ended_same_model_llm_judge"]["numerator"] == 2
    assert summary["answer_correctness"]["open_ended_same_model_llm_judge"]["denominator"] == 3
    assert summary["generation"]["valid_outputs"] == 6
    md = render_markdown({"summary": summary, "run_metadata": {"model": "deepseek-flash"}})
    assert "单次真实运行" in md and "失败保留" in md


def test_budgeted_llm_retries_consume_calls_and_failed_reservation(tmp_path):
    store = StudioStore(tmp_path / "s.sqlite")
    job = store.create_job(kind="multihop_e2e", params={}, max_network_calls=2, max_total_tokens=20000)
    store.claim_next("w")
    attempts = {"n": 0}

    def flaky(messages, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RetryableLLMError("429 transient")
        return RawCall(content="{}", model="deepseek-flash", prompt_tokens=100, completion_tokens=20)

    llm = BudgetedLLM(offline_settings(tmp_path), store, job["id"], transport=flaky, max_retries=1, sleep_fn=lambda _: None)
    resp = llm.chat([{"role": "user", "content": "x"}], stage="generate", max_tokens=20)
    assert attempts["n"] == 2 and resp.attempts == 2
    usage = store.usage(job["id"])
    assert usage["attempts"] == 2 and usage["settled_attempts"] == 1 and usage["failed_unknown_attempts"] == 1
    assert usage["total_tokens"] == 120 and usage["committed_tokens"] > 120
    with pytest.raises(BudgetExceeded):
        llm.chat([{"role": "user", "content": "again"}], stage="generate", max_tokens=20)
    assert attempts["n"] == 2  # no packet sent after budget exhaustion


def test_summary_separates_schema_valid_outputs_from_api_responses_and_judge_errors():
    refused = {"answer": "Insufficient information.", "refused": True, "claims": []}
    truncated = {"answer": "", "refused": False, "claims": []}
    answered = {"answer": "Yes, supported.", "refused": False, "claims": [{"text": "a", "passage_ids": ["P1"]}]}
    rows = [
        {"id": "t1", "question_type": "temporal_query", "answerable": True, "gold_answer": "no", "generation": truncated, "passages": [{"passage_id": "P1"}], "parse_error": "Expecting value: line 1 column 1"},
        {"id": "c1", "question_type": "comparison_query", "answerable": True, "gold_answer": "yes", "generation": answered, "passages": [{"passage_id": "P1"}]},
        {"id": "n1", "question_type": "null_query", "answerable": False, "gold_answer": "Insufficient information.", "generation": refused, "passages": [{"passage_id": "P1"}]},
    ]
    s = summarize_e2e(rows)
    g = s["generation"]
    assert g["responses_received"] == 3 and g["valid_outputs"] == 2 and g["schema_valid"] == 2
    assert g["parse_or_schema_failures"] == 1 and g["schema_valid_rate_within_responses"] == pytest.approx(2 / 3, abs=1e-6)
    # Truncated/format-invalid answers are in the fixed accuracy denominator but
    # not in the "schema-valid answered" citation subset.
    assert s["answer_correctness"]["closed_form_deterministic"]["denominator"] == 2
    assert s["answer_correctness"]["closed_form_deterministic"]["numerator"] == 1
    assert s["citation_validity_deterministic"]["numerator"] == 1
    assert s["citation_validity_deterministic"]["denominator"] == 1
    assert s["citation_validity_all_answerable_including_refusal_and_errors"]["numerator"] == 1
    assert s["citation_validity_all_answerable_including_refusal_and_errors"]["denominator"] == 2


def test_budgeted_llm_does_not_send_when_token_budget_too_small(tmp_path):
    store = StudioStore(tmp_path / "s.sqlite")
    job = store.create_job(kind="multihop_e2e", params={}, max_network_calls=10, max_total_tokens=100)
    store.claim_next("w")
    called = []

    def transport(messages, **kwargs):
        called.append(1)
        return RawCall(content="{}", model="fake", prompt_tokens=10, completion_tokens=2)

    llm = BudgetedLLM(offline_settings(tmp_path), store, job["id"], transport=transport)
    with pytest.raises(BudgetExceeded) as exc:
        llm.chat([{"role": "user", "content": "long " * 100}], stage="generate", max_tokens=20)
    assert exc.value.kind == "total_tokens" and called == []
    assert store.usage(job["id"])["attempts"] == 0


def test_budgeted_llm_min_interval_paces_real_call_starts(tmp_path):
    store = StudioStore(tmp_path / "s.sqlite")
    job = store.create_job(kind="multihop_e2e", params={"min_call_interval_seconds": 0.06}, max_network_calls=4, max_total_tokens=100000)
    store.claim_next("w")

    def transport(messages, **kwargs):
        return RawCall(content="{}", model="fake", prompt_tokens=10, completion_tokens=2)

    llm = BudgetedLLM(offline_settings(tmp_path), store, job["id"], transport=transport, min_interval_seconds=0.06)
    started = time.monotonic()
    llm.chat([{"role": "user", "content": "one"}], stage="generate", max_tokens=20)
    llm.chat([{"role": "user", "content": "two"}], stage="generate", max_tokens=20)
    elapsed = time.monotonic() - started
    assert elapsed >= 0.045, elapsed


def test_real_engine_with_fake_transport_persists_results_and_usage(tmp_path):
    store = StudioStore(tmp_path / "s.sqlite")
    params = {"scope": "ids", "ids": ["MH-Q0115", "MH-Q0516"]}
    job = store.create_job(kind="multihop_e2e", params=params, max_network_calls=12, max_total_tokens=500000)
    transcript = []

    def fake_transport(messages, *, model, temperature, max_tokens, json_mode, timeout):
        transcript.append("\n".join(m["content"] for m in messages))
        if messages[0]["content"] == JUDGE_SYSTEM:
            user = json.loads(messages[1]["content"])
            n = len(user["candidate_claims"])
            return RawCall(json.dumps({"answer_correct": True, "claims_supported": [True] * n, "rationale": "fake judge"}), "fake-judge", 80, 20)
        if "MH-Q0115" in messages[1]["content"] or "first letter of the Asian country" in messages[1]["content"]:
            return RawCall(json.dumps({"answer": "Insufficient information.", "refused": True, "claims": []}), "fake-gen", 100, 15, finish_reason="stop")
        return RawCall(json.dumps({"answer": "Sam Bankman-Fried", "refused": False, "claims": [{"text": "The person described is Sam Bankman-Fried.", "passage_ids": ["P1"]}]}), "fake-gen", 120, 25, finish_reason="stop")

    def executor(job_id, s, worker_id):
        llm = BudgetedLLM(offline_settings(tmp_path), s, job_id, transport=fake_transport)
        return run_multihop_e2e(job_id, s, settings=offline_settings(tmp_path), llm=llm)

    worker = JobWorker(store, lease_seconds=5, executor=executor)
    done = worker.run_once()
    assert done["status"] == "succeeded", done
    s = done["result"]["summary"]
    assert s["sample"]["total"] == 2 and s["generation"]["valid_outputs"] == 2
    assert s["abstention"]["null_abstain_recall"]["numerator"] == 1
    assert s["abstention"]["answerable_false_abstention"]["numerator"] == 0
    assert s["answer_correctness"]["open_ended_same_model_llm_judge"]["numerator"] == 1
    assert s["judge"]["invoked"] == 1 and s["judge"]["errors"] == 0
    usage = s["usage"]
    assert usage["attempts"] == 3 and usage["settled_attempts"] == 3 and usage["total_tokens"] == (100+15+120+25+80+20)
    items = store.list_items(job["id"])
    assert {i["stage"] for i in items} == {"generated", "judged"}
    original = store.get_item(job["id"], "MH-Q0516", "generated")
    assert original["generation"]["parsed"] is True and original["effective_refused"] is False
    assert len(transcript) == 3
    assert all("gold_reference_facts" not in t for t in transcript[:2])  # generation prompts never contain evaluator-only gold facts
    assert done["result"]["summary"]["groundedness_llm_judged"]["evaluated_claims"] == 1
