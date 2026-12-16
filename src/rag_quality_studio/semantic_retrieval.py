"""Optional dense semantic retrieval + hybrid RRF candidate for MultiHop-RAG v2.

Extra local dependency (not required for v1 offline tests):
    pip install fastembed==0.10.0 click==8.3.1
Model: BAAI/bge-small-en-v1.5 (MIT, 384-d ONNX CPU). Model cache lives outside git.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .config import ROOT
from .public_benchmark import PublicBM25Retriever, PublicDoc, tokenize_en

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = ROOT / ".cache" / "embeddings"
MODEL_CACHE = ROOT.parent / "_models" / "fastembed"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class DenseRetriever:
    def __init__(self, docs: list[PublicDoc], model_name: str = EMBED_MODEL, max_length: int = 512):
        # Users with restricted huggingface.co can set HF_ENDPOINT=https://hf-mirror.com
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from fastembed import TextEmbedding

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.docs = docs
        self.model_name = model_name
        self.cache_file = CACHE_DIR / f"multihop_docs_{model_name.replace('/', '_')}_{max_length}.npy"
        self.model = TextEmbedding(model_name=model_name, cache_dir=str(MODEL_CACHE), providers=["CPUExecutionProvider"], **{"max_length": max_length})
        if self.cache_file.exists():
            self.doc_vectors = np.load(self.cache_file)
        else:
            texts = [f"{d.title}. {d.body}" for d in docs]
            vectors = np.asarray(list(self.model.embed(texts, batch_size=16)), dtype=np.float32)
            self.doc_vectors = _normalize(vectors)
            np.save(self.cache_file, self.doc_vectors)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = _normalize(np.asarray(list(self.model.embed([query])), dtype=np.float32))[0]
        scores = self.doc_vectors @ q
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.docs[int(i)].doc_id, round(float(scores[int(i)]), 6)) for i in order]


class HybridRRFRetriever:
    """Reciprocal-rank fusion of BM25 ranker and dense semantic ranker; no tuned score scaling."""
    def __init__(self, docs: list[PublicDoc], rrf_k: int = 60, bm25_weight: float = 1.0, dense_weight: float = 1.0):
        self.docs = docs
        self.bm25 = PublicBM25Retriever(docs, title_weight=1)
        self.dense = DenseRetriever(docs)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        pool = max(100, k * 10)
        fused: dict[str, float] = {}
        for weight, route in ((self.bm25_weight, self.bm25.search(query, k=pool)), (self.dense_weight, self.dense.search(query, k=pool))):
            for rank, (doc_id, _score) in enumerate(route, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + weight / (self.rrf_k + rank)
        return [(doc_id, round(score, 8)) for doc_id, score in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
