from collections import Counter


def test_knowledge_base_counts_and_integrity(docs, chunks):
    assert len(docs) == 12
    assert len(chunks) == 62
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.doc_id.startswith("KB-")
        assert c.title and c.section and c.text
        assert c.chunk_id.startswith(c.doc_id + "#s")
    counts = Counter(c.doc_id for c in chunks)
    assert counts["KB-001"] == 5
    assert counts["KB-004"] == 6
    assert counts["KB-007"] == 6
    assert counts["KB-012"] == 5


def test_eval_dataset_shape(cases):
    assert len(cases) == 60
    assert len({c["id"] for c in cases}) == 60
    assert sum(c["answerable"] for c in cases) == 48
    assert sum(not c["answerable"] for c in cases) == 12
    for c in cases:
        assert c["question"] and c["reference_answer"] and c["category"]
        if c["answerable"]:
            assert c["expected_docs"] and c["expected_chunks"] and c["required_facts"]
            assert c["expected_chunks"][0].split("#")[0] == c["expected_docs"][0]
        else:
            assert c["expected_docs"] == [] and c["required_facts"] == []


def test_required_facts_are_grounded_in_reference(cases):
    from rag_quality_studio.metrics import normalize_for_match

    for case in cases:
        if not case["answerable"]:
            continue
        ref = normalize_for_match(case["reference_answer"])
        for group in case["required_facts"]:
            assert any(normalize_for_match(alt) in ref for alt in group), (case["id"], group)
