from rag_quality_studio.config import load_run_config
from rag_quality_studio.retrieval import (
    DEFAULT_SYNONYMS,
    BaselineCharRetriever,
    CandidateWordRetriever,
    build_retriever,
    char_bigram_tokens,
    expand_query_tokens,
)


def _recall_mrr(retriever, cases, k):
    recalls, mrrs = [], []
    for case in cases:
        if not case["answerable"]:
            continue
        got = [h.chunk.chunk_id for h in retriever.retrieve(case["question"], top_k=k)]
        exp = set(case["expected_chunks"])
        recalls.append(sum(1 for c in exp if c in got) / len(exp))
        mrrs.append(next((1 / (i + 1) for i, c in enumerate(got) if c in exp), 0.0))
    return sum(recalls) / len(recalls), sum(mrrs) / len(mrrs)


def test_bigrm_baseline_expected_top_hit(chunks, cases):
    retriever = BaselineCharRetriever(chunks)
    case = next(c for c in cases if c["id"] == "RAG-001")
    hits = retriever.retrieve(case["question"], top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == "KB-001#s1"
    assert hits[0].rank == 1


def test_candidate_beats_or_matches_baseline_and_repairs_miss(chunks, cases):
    b = BaselineCharRetriever(chunks)
    cfg = load_run_config("candidate")
    c = build_retriever(chunks, cfg)
    br, bm = _recall_mrr(b, cases, 1)
    cr, cm = _recall_mrr(c, cases, 3)
    assert cr >= br
    assert cm >= bm
    assert cr == 1.0
    # RAG-010 is the baseline's known hard case; candidate must retrieve the gold section.
    case = next(x for x in cases if x["id"] == "RAG-010")
    got = [h.chunk.chunk_id for h in c.retrieve(case["question"], top_k=3)]
    assert "KB-003#s2" in got


def test_candidate_is_bounded_and_cites_real_chunks(chunks):
    c = CandidateWordRetriever(chunks)
    hits = c.retrieve("研发岗位的试用期是多久？", top_k=3)
    assert 1 <= len(hits) <= 3
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(h.chunk.chunk_id in {x.chunk_id for x in chunks} for h in hits)
    assert any(h.chunk.chunk_id == "KB-001#s3" for h in hits)


def test_synonym_expansion_only_applies_to_matching_terms():
    plain = expand_query_tokens("研发岗位的试用期是多久？", synonyms=DEFAULT_SYNONYMS)
    expanded = expand_query_tokens("员工怎么请假？", synonyms=DEFAULT_SYNONYMS)
    assert "休假" in expanded and "病假" in expanded
    assert "休假" not in plain and "病假" not in plain


def test_unknown_strategy_rejected(chunks):
    import pytest

    with pytest.raises(ValueError):
        build_retriever(chunks, {"retrieval": {"strategy": "does-not-exist"}})


def test_char_ngram_normalization():
    tokens = char_bigram_tokens("VPN 怎么连接？")
    assert "vpn" in tokens
    assert all(len(t) >= 2 for t in tokens)
