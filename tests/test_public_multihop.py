from collections import Counter

from rag_quality_studio.public_benchmark import (
    decompose_query,
    evaluate_retrieval,
    load_public_corpus,
    load_public_queries,
    tokenize_en,
)


def test_multihop_real_snapshot_integrity():
    docs = load_public_corpus()
    queries = load_public_queries(docs)
    assert len(docs) == 609
    assert len(queries) == 2556
    assert len({d.doc_id for d in docs}) == 609
    assert len({d.url for d in docs if d.url}) == len([d for d in docs if d.url])
    types = Counter(q["question_type"] for q in queries)
    assert types == {"comparison_query": 856, "inference_query": 816, "temporal_query": 583, "null_query": 301}
    answerable = [q for q in queries if q["answerable"]]
    nulls = [q for q in queries if not q["answerable"]]
    assert len(answerable) == 2255 and len(nulls) == 301
    assert all(2 <= len(q["expected_doc_ids"]) <= 4 for q in answerable)
    assert all(q["expected_doc_ids"] == [] for q in nulls)
    assert all(set(q["expected_doc_ids"]) <= {d.doc_id for d in docs} for q in answerable)


def test_english_tokenizer():
    tokens = tokenize_en("Who was the CEO of FTX in 2023?")
    assert tokens == ["ceo", "ftx", "2023"]


def test_decompose_query_is_deterministic_and_filters_short_fragments():
    q = "Which company was founded first, Alpha or Beta, and who is its current CEO in 2023?"
    parts = decompose_query(q)
    assert parts == decompose_query(q)
    assert len(parts) >= 2
    assert all(len(tokenize_en(p)) >= 3 for p in parts)


def test_retrieval_metrics_toy_example():
    queries = [
        {"id": "q1", "answerable": True, "question_type": "comparison_query", "expected_doc_ids": ["D1", "D2"]},
        {"id": "q2", "answerable": True, "question_type": "inference_query", "expected_doc_ids": ["D3"]},
        {"id": "q3", "answerable": False, "question_type": "null_query", "expected_doc_ids": []},
    ]
    rankings = {"q1": ["D1", "D3", "D2"], "q2": ["D4", "D3"]}
    r = evaluate_retrieval(queries, rankings, ks=[1, 3])
    assert r["evaluated_queries"] == 2 and r["excluded_null"] == 1
    # @1: q1 recall 1/2, q2 0 -> mean .25; no all-hit; MRR .5
    assert r["ks"]["1"]["mean_evidence_recall"] == 0.25
    assert r["ks"]["1"]["all_evidence_hit_rate"] == 0.0
    assert r["ks"]["1"]["mrr"] == 0.5
    # @3: q1 recall 1, q2 recall 1 -> mean1; both all-hit; q2 rr=1/2
    assert r["ks"]["3"]["mean_evidence_recall"] == 1.0
    assert r["ks"]["3"]["all_evidence_hit_rate"] == 1.0
    assert r["ks"]["3"]["mrr"] == 0.75
