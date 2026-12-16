from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, asdict
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from .knowledge_base import Chunk

jieba.setLogLevel(logging.ERROR)

# General HR/IT vocabulary variants used only by the candidate retriever.
# It is intentionally modest and transparent so the ablation is explainable.
DEFAULT_SYNONYMS: dict[str, list[str]] = {
    "请假": ["休假", "假期", "年假", "病假", "事假"],
    "年假": ["年休假", "带薪年假", "年度休假"],
    "病假": ["疾病休假", "看病休假"],
    "事假": ["私事请假", "无薪假"],
    "报销": ["报账", "费用报销", "申请报销"],
    "发票": ["票据", "凭证"],
    "出差": ["差旅", "因公外出"],
    "住宿": ["酒店", "宾馆", "住宿费"],
    "电脑": ["笔记本", "计算机", "办公设备"],
    "笔记本": ["笔记本电脑", "电脑", "计算机"],
    "显示器": ["外接屏幕", "屏幕"],
    "密码": ["口令", "账号密码", "登录密码"],
    "vpn": ["虚拟专用网络", "远程接入"],
    "远程": ["居家办公", "在家办公", "远程办公"],
    "居家": ["远程办公", "在家办公"],
    "加班": ["延时工作", "超时工作", "加班费", "调休"],
    "调休": ["补休", "倒休"],
    "迟到": ["晚到", "考勤异常"],
    "离职": ["辞职", "解除劳动合同", "离职手续"],
    "入职": ["报到", "新员工", "入职手续"],
    "培训": ["课程", "学习", "培养"],
    "晋升": ["升职", "晋级", "职级晋升"],
    "发薪": ["发工资", "工资发放", "薪资发放"],
    "工资": ["薪资", "薪酬"],
    "加班费": ["加班工资", "延时加班费"],
    "采购": ["购买", "请购"],
    "验收": ["到货验收", "交付验收"],
    "报销时限": ["多久报销", "报销期限", "多久内报销"],
    "设备": ["资产", "办公设备", "IT设备"],
    "丢失": ["遗失", "被盗", "找不到"],
    "绩效": ["考核", "绩效评估"],
    "转正": ["试用期结束", "试用期考核", "通过试用期"],
}

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "吗", "呢", "啊", "呀",
    "请问", "一下", "我们", "我", "公司", "员工", "可以", "需要", "如何", "怎么",
    "怎么办", "多少", "哪些", "是否", "有", "要", "能", "会", "将", "把", "被",
    "对", "对于", "如果", "关于", "以及", "什么", "时候", "这个", "那个", "还",
    "吗？", "么", "吧", "给", "向", "从", "到", "为", "按", "按照", "时", "时？",
}
PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)


@dataclass(frozen=True)
class RetrievalHit:
    rank: int
    score: float
    chunk: Chunk

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chunk"] = self.chunk.to_dict()
        return data


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def char_bigram_tokens(text: str) -> list[str]:
    """Cheap Chinese-friendly sparse tokenizer: character bigrams + ASCII terms."""
    s = normalize_text(text)
    compact = "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", s))
    grams = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))]
    ascii_terms = re.findall(r"[a-z0-9]{2,}", s)
    return grams + ascii_terms


def jieba_tokens(text: str) -> list[str]:
    norm = normalize_text(text)
    out: list[str] = []
    for token in jieba.lcut(norm):
        token = token.strip()
        if not token or PUNCT_RE.match(token) or token in STOPWORDS:
            continue
        out.append(token)
    return out


def expand_query_tokens(query: str, synonyms: dict[str, list[str]] | None = None) -> list[str]:
    synonyms = synonyms if synonyms is not None else DEFAULT_SYNONYMS
    norm = normalize_text(query)
    tokens = jieba_tokens(query)
    expanded = list(tokens)
    for key, options in synonyms.items():
        k = normalize_text(key)
        if k and k in norm:
            for option in options:
                for tok in jieba_tokens(option):
                    if tok not in expanded:
                        expanded.append(tok)
    return expanded


class BaseBM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        raise NotImplementedError


class BaselineCharRetriever(BaseBM25Retriever):
    """Naive baseline: raw query, char-bigram BM25 over section body only, top-1 default."""

    def __init__(self, chunks: list[Chunk]):
        super().__init__(chunks)
        self.tokenizer = char_bigram_tokens
        self.index = BM25Okapi([self.tokenizer(c.text) or ["_empty_"] for c in chunks])

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        k = top_k or 1
        q = self.tokenizer(query)
        scores = self.index.get_scores(q) if q else [0.0] * len(self.chunks)
        order = sorted(range(len(self.chunks)), key=lambda i: (-float(scores[i]), i))[:k]
        return [
            RetrievalHit(rank=rank, score=round(float(scores[i]), 6), chunk=self.chunks[i])
            for rank, i in enumerate(order, start=1)
        ]


class CandidateWordRetriever(BaseBM25Retriever):
    """Candidate: section-aware weighted index, HR/IT synonym expansion and rerank."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        expand_synonyms: bool = True,
        title_weight: int = 3,
        section_weight: int = 2,
        rerank: bool = True,
        relative_score_cutoff: float = 0.80,
    ):
        super().__init__(chunks)
        self.expand_synonyms = expand_synonyms
        self.title_weight = title_weight
        self.section_weight = section_weight
        self.rerank = rerank
        self.relative_score_cutoff = relative_score_cutoff
        corpus: list[list[str]] = []
        for c in chunks:
            title_tokens = jieba_tokens(c.title)
            section_tokens = jieba_tokens(c.section)
            body_tokens = jieba_tokens(c.text)
            corpus.append(title_tokens * title_weight + section_tokens * section_weight + body_tokens)
        self.index = BM25Okapi([tokens or ["_empty_"] for tokens in corpus])

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        k = top_k or 3
        q_tokens = expand_query_tokens(query) if self.expand_synonyms else jieba_tokens(query)
        unique_q = list(dict.fromkeys(q_tokens))
        scores = self.index.get_scores(q_tokens) if q_tokens else [0.0] * len(self.chunks)
        # Rerank a small candidate pool using title/section field agreement. This is
        # deterministic, cheap and easy to explain in an interview.
        pool_n = min(len(self.chunks), max(k * 3, 8))
        pool = sorted(range(len(self.chunks)), key=lambda i: (-float(scores[i]), i))[:pool_n]
        reranked: list[tuple[float, int, float]] = []
        for i in pool:
            c = self.chunks[i]
            title_tokens = set(jieba_tokens(c.title))
            section_tokens = set(jieba_tokens(c.section))
            title_overlap = sum(1 for t in unique_q if t in title_tokens)
            section_overlap = sum(1 for t in unique_q if t in section_tokens)
            bonus = 0.0
            if self.rerank and unique_q:
                bonus = 1.4 * (title_overlap / len(unique_q)) + 1.0 * (section_overlap / len(unique_q))
            final = float(scores[i]) + bonus
            reranked.append((final, i, float(scores[i])))
        reranked.sort(key=lambda x: (-x[0], x[1]))
        # Confidence-gap filtering: do not stuff low-score chunks into the prompt
        # merely to hit a fixed Top-K. Always keep the highest-ranked chunk and
        # retain additional hits only when they are close to the top score.
        selected = reranked[:1]
        if reranked and k > 1 and reranked[0][0] > 0:
            floor = reranked[0][0] * self.relative_score_cutoff
            selected += [item for item in reranked[1:k] if item[0] >= floor and item[0] > 0]
        return [
            RetrievalHit(rank=rank, score=round(final, 6), chunk=self.chunks[i])
            for rank, (final, i, _base) in enumerate(selected, start=1)
        ]


def build_retriever(chunks: list[Chunk], config: dict[str, Any]) -> BaseBM25Retriever:
    r = config.get("retrieval", {})
    strategy = r.get("strategy", "char_bm25")
    if strategy == "char_bm25":
        return BaselineCharRetriever(chunks)
    if strategy == "jieba_weighted_bm25":
        return CandidateWordRetriever(
            chunks,
            expand_synonyms=bool(r.get("expand_synonyms", True)),
            title_weight=int(r.get("title_weight", 3)),
            section_weight=int(r.get("section_weight", 2)),
            rerank=bool(r.get("rerank", True)),
            relative_score_cutoff=float(r.get("relative_score_cutoff", 0.80)),
        )
    raise ValueError(f"Unknown retrieval strategy: {strategy}")


def retrieve_for_config(chunks: list[Chunk], query: str, config: dict[str, Any]) -> list[RetrievalHit]:
    retriever = build_retriever(chunks, config)
    return retriever.retrieve(query, top_k=int(config.get("retrieval", {}).get("top_k", 1)))
