"""Real public MultiHop-RAG benchmark adapter + deterministic retrieval evaluation (v2)."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from .config import ROOT

PUBLIC_DIR = ROOT / "datasets" / "public" / "multihop_rag"
WORD_RE = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to in on for with by from as at is are was were be been being this that these those it its their his her he she they them we you your i our which who whom what when where why how not no but if then than so such can could should would may might will just also into about over after before between during under again further once here there all any both each few more most other some only own same too very s t d ll m o re ve y".split())


def tokenize_en(text: str) -> list[str]:
    return [w for w in WORD_RE.findall((text or "").lower()) if len(w) > 1 and w not in STOP]


@dataclass(frozen=True)
class PublicDoc:
    doc_id: str
    title: str
    source: str | None
    published_at: str | None
    category: str | None
    url: str | None
    body: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def load_public_corpus(path: Path | None = None) -> list[PublicDoc]:
    path = path or PUBLIC_DIR / "corpus.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    docs: list[PublicDoc] = []
    seen_urls: set[str] = set()
    for i, row in enumerate(raw):
        doc_id = f"MH-D{i+1:03d}"
        url = row.get("url")
        # stable identifier by row index; assert no duplicate url in corpus
        if url:
            if url in seen_urls:
                raise ValueError(f"Duplicate corpus url: {url}")
            seen_urls.add(url)
        docs.append(PublicDoc(doc_id=doc_id, title=row.get("title") or "", source=row.get("source"), published_at=row.get("published_at"), category=row.get("category"), url=url, body=row.get("body") or ""))
    return docs


def load_public_queries(docs: list[PublicDoc], path: Path | None = None) -> list[dict[str, Any]]:
    path = path or PUBLIC_DIR / "MultiHopRAG.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    url_to_id = {d.url: d.doc_id for d in docs if d.url}
    title_to_id: dict[str, str] = {}
    for d in docs:
        # titles are unique in this snapshot; keep first if not
        title_to_id.setdefault(d.title, d.doc_id)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(raw):
        ev = row.get("evidence_list") or []
        expected: list[str] = []
        for e in ev:
            did = url_to_id.get(e.get("url")) or title_to_id.get(e.get("title") or "")
            if did is None:
                raise ValueError(f"Unmapped evidence for query {i}: {e.get('title')}")
            if did not in expected:
                expected.append(did)
        qtype = row.get("question_type") or "unknown"
        out.append({
            "id": f"MH-Q{i+1:04d}", "query": row.get("query", ""), "answer": row.get("answer", ""),
            "question_type": qtype, "answerable": qtype != "null_query",
            "expected_doc_ids": expected,
            "evidence": [{"doc_id": url_to_id.get(e.get("url")) or title_to_id.get(e.get("title") or ""), "title": e.get("title"), "url": e.get("url"), "source": e.get("source"), "published_at": e.get("published_at"), "fact": e.get("fact")} for e in ev],
        })
    return out


def corpus_stats(docs: list[PublicDoc], queries: list[dict[str, Any]]) -> dict[str, Any]:
    ev_counts = Counter(len(q["expected_doc_ids"]) for q in queries if q["answerable"])
    return {"documents": len(docs), "queries": len(queries), "question_types": dict(Counter(q["question_type"] for q in queries)), "answerable": sum(q["answerable"] for q in queries), "null": sum(not q["answerable"] for q in queries), "evidence_doc_count_distribution": dict(sorted(ev_counts.items()))}


class PublicBM25Retriever:
    """Transparent baseline: lowercase word tokens of title + full body, no embeddings/expansion."""
    def __init__(self, docs: list[PublicDoc], title_weight: int = 1):
        self.docs = docs
        self.title_weight = title_weight
        self.tokens = [tokenize_en(d.title) * title_weight + tokenize_en(d.body) or ["_empty_"] for d in docs]
        self.index = BM25Okapi(self.tokens)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        ids = list(range(len(self.docs)))
        scores = self.index.get_scores(tokenize_en(query))
        order = sorted(ids, key=lambda i: (-float(scores[i]), i))[:k]
        return [(self.docs[i].doc_id, round(float(scores[i]), 6)) for i in order]


CLAUSE_SPLIT_RE = re.compile(r"[,;?]|\b(?:and|while|whereas|but|compared with|as well as)\b", re.IGNORECASE)


def decompose_query(query: str) -> list[str]:
    """Cheap deterministic multi-query decomposition for long multi-hop questions."""
    parts = [p.strip(" .") for p in CLAUSE_SPLIT_RE.split(query or "") if p and p.strip(" .")]
    query_tokens = tokenize_en(query)
    subs: list[str] = []
    for part in parts:
        toks = tokenize_en(part)
        # Keep clauses with enough content words; very short fragments are noisy.
        if len(toks) >= 3 and toks != query_tokens:
            subs.append(part)
    # Stable deduplication
    return list(dict.fromkeys(subs))


class MultiQueryBM25Retriever(PublicBM25Retriever):
    """Original-query BM25 fused with BM25 rankings of decomposed subqueries via RRF."""
    def __init__(self, docs: list[PublicDoc], rrf_k: int = 60, include_original_twice: bool = True):
        super().__init__(docs, title_weight=1)
        self.rrf_k = rrf_k
        self.include_original_twice = include_original_twice

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        pool_k = max(50, k * 5)
        routes = [query]
        routes.extend(decompose_query(query))
        if self.include_original_twice:
            routes.append(query)
        fused: dict[str, float] = {}
        for route in routes:
            for rank, (doc_id, _score) in enumerate(super().search(route, k=pool_k), start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        order = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(doc_id, round(score, 8)) for doc_id, score in order]


def evaluate_retrieval(queries: list[dict[str, Any]], rankings: dict[str, list[str]], ks: list[int] | None = None) -> dict[str, Any]:
    ks = ks or [1, 3, 5, 10]
    usable = [q for q in queries if q["answerable"] and q["expected_doc_ids"]]
    summary: dict[str, Any] = {"evaluated_queries": len(usable), "excluded_null": sum(not q["answerable"] for q in queries), "ks": {}}
    for k in ks:
        recall_sum = 0.0
        all_hit = 0
        mrr_sum = 0.0
        by_type: dict[str, list[float]] = {}
        for q in usable:
            got = rankings.get(q["id"], [])[:k]
            expected = set(q["expected_doc_ids"])
            hit = len(expected & set(got))
            rec = hit / len(expected)
            recall_sum += rec
            if expected <= set(got):
                all_hit += 1
            rr = next((1.0 / (rank + 1) for rank, doc in enumerate(got) if doc in expected), 0.0)
            mrr_sum += rr
            by_type.setdefault(q["question_type"], []).append(rec)
        n = len(usable)
        summary["ks"][str(k)] = {"mean_evidence_recall": recall_sum / n, "all_evidence_hit_rate": all_hit / n, "mrr": mrr_sum / n, "recall_by_type": {t: sum(v) / len(v) for t, v in sorted(by_type.items())}}
    return summary


def run_multihop_baseline(max_k: int = 10) -> dict[str, Any]:
    docs = load_public_corpus()
    queries = load_public_queries(docs)
    retriever = PublicBM25Retriever(docs)
    rankings = {q["id"]: [d for d, _ in retriever.search(q["query"], k=max_k)] for q in queries}
    return {"benchmark": "MultiHop-RAG", "source_license": "ODC-BY-1.0", "documents": len(docs), "queries": len(queries), "retriever": "BM25Okapi word tokens title+body, no expansion", "retrieval": evaluate_retrieval(queries, rankings, ks=[1, 3, 5, 10])}


def _hash_order(seed: str, query_id: str) -> str:
    return hashlib.sha256(f"{seed}|{query_id}".encode("utf-8")).hexdigest()


def make_split_manifest(queries: list[dict[str, Any]], seed: str = "rqs-v2-20261216", dev_fraction: float = 0.25, e2e_per_type: int = 40) -> dict[str, Any]:
    """Deterministic, label-balanced, pre-registered split. No model output was consulted."""
    manifest: dict[str, Any] = {"protocol": "RQS-MultiHop-v2.0", "seed": seed, "dev_fraction": dev_fraction, "e2e_per_type": e2e_per_type, "queries": {}, "sha256": {}}
    for qtype in sorted({q["question_type"] for q in queries}):
        group = [q for q in queries if q["question_type"] == qtype]
        ordered = sorted(group, key=lambda q: _hash_order(seed, q["id"]))
        dev_n = round(len(ordered) * dev_fraction)
        dev, test = ordered[:dev_n], ordered[dev_n:]
        e2e_ids = [q["id"] for q in test[:e2e_per_type]]
        for q in ordered:
            manifest["queries"][q["id"]] = {"question_type": qtype, "split": "dev" if q in dev else "test", "e2e_eval": q["id"] in e2e_ids}
        manifest["sha256"][qtype] = {"total": len(ordered), "dev": len(dev), "test": len(test), "e2e_eval": len(e2e_ids)}
    manifest["totals"] = {"total": len(queries), "dev": sum(1 for x in manifest["queries"].values() if x["split"] == "dev"), "test": sum(1 for x in manifest["queries"].values() if x["split"] == "test"), "e2e_eval": sum(1 for x in manifest["queries"].values() if x["e2e_eval"])}
    return manifest


def write_split_manifest() -> Path:
    docs = load_public_corpus()
    queries = load_public_queries(docs)
    manifest = make_split_manifest(queries)
    out = PUBLIC_DIR / "derived"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "split_manifest_v1.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


if __name__ == "__main__":
    result = run_multihop_baseline()
    out = ROOT / "reports" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "multihop_bm25_baseline.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
