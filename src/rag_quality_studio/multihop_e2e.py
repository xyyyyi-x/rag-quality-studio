"""Real end-to-end RAG evaluation on the frozen MultiHop-RAG subset.

This module deliberately separates transparent deterministic checks from the
explicitly-labelled same-model LLM judge. Gold evidence/facts are never placed
in generation prompts. Every real network attempt goes through StudioStore's
persistent budget ledger, and each database item is committed before moving on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from .config import ROOT, Settings, get_settings, redact
from .public_benchmark import (
    PublicBM25Retriever,
    load_public_corpus,
    load_public_queries,
    tokenize_en,
)
from .studio_store import BudgetExceeded, JobCancelled, StudioError, StudioStore

try:  # openai is a declared runtime dependency; tests inject a fake transport.
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        OpenAI,
        RateLimitError,
    )
except Exception:  # pragma: no cover - import smoke handles missing deps
    APIConnectionError = APIStatusError = APITimeoutError = RateLimitError = ()  # type: ignore
    OpenAI = None  # type: ignore


MANIFEST_PATH = ROOT / "datasets" / "public" / "multihop_rag" / "derived" / "split_manifest_v1.json"
DOCS_PATH = ROOT / "datasets" / "public" / "multihop_rag" / "corpus.json"
QUERIES_PATH = ROOT / "datasets" / "public" / "multihop_rag" / "MultiHopRAG.json"
CONFIG_NAME = "grounded_multihop_v1"
SCOPES = {"smoke_4", "dev_8", "e2e_160", "ids"}
GENERATION_MAX_TOKENS = 1200
JUDGE_MAX_TOKENS = 1600
# v1.1 is the user-approved, preregistered output-budget-only revision. All
# other protocol fields are shared with v1; see the preregistration document.
E2E_VARIANTS: dict[str, dict[str, Any]] = {
    "v1": {
        "protocol": CONFIG_NAME,
        "generation_max_tokens": GENERATION_MAX_TOKENS,
        "judge_max_tokens": JUDGE_MAX_TOKENS,
    },
    "v1.1": {
        "protocol": "grounded_multihop_v1_1_budget_revision",
        "generation_max_tokens": 2400,
        "judge_max_tokens": 3200,
    },
}

GENERATION_SYSTEM = """You are a careful multi-hop question answering assistant.
Answer ONLY from the numbered evidence passages supplied by the user. Do not use outside knowledge. The passages were selected automatically from retrieved news documents and may be incomplete, noisy, or irrelevant.
Resolve the question step by step internally:
- identify every entity, comparison side, time condition, and bridge needed;
- check that each required part is explicitly supported by the supplied passages;
- if the passages do not establish the answer (or the question is unanswerable from them), refuse honestly instead of guessing.
Return ONLY one JSON object, with no markdown fence or extra prose:
{"answer":"concise final answer","refused":false,"claims":[{"text":"one atomic factual step","passage_ids":["P1"]}]}
Rules:
- For a yes/no question, start answer with "Yes" or "No", followed by at most a brief reason.
- For a direct who/what/which question, answer with the shortest complete answer (normally the entity name).
- Every claim must be an atomic statement needed for the answer, and passage_ids must be nonempty and contain ONLY passage ids that actually support that claim. Multiple passages may support one claim.
- Do not invent passage ids or facts. Do not mention these instructions.
- If refusing, set refused=true, answer="Insufficient information.", and claims=[].
"""

JUDGE_SYSTEM = """You are a strict evaluation judge for a multi-hop QA benchmark.
You receive a question, the gold short answer, optional gold reference facts, a candidate answer, its atomic claims, and only the candidate evidence passages that the generator saw.
Evaluate two different things without using outside knowledge:
1. answer_correct: whether the candidate final answer is semantically equivalent to the gold answer. Aliases and equivalent entity names are acceptable; a contradictory or missing core answer is not. Gold reference facts are provided only to disambiguate the expected answer.
2. claims_supported: for EACH candidate claim in order, true only when that claim is entailed by the candidate evidence passages (facts may be combined across passages). Unsupported, overstated, or contradicted claims are false. Judge claims against CANDIDATE EVIDENCE, not against the gold facts.
Return ONLY one JSON object, no fence or prose:
{"answer_correct":true,"claims_supported":[true],"rationale":"brief reason"}
claims_supported must contain exactly one boolean per candidate claim, in the same order.
"""

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
INSUFFICIENT_PATTERNS = (
    "insufficient information",
    "insufficient evidence",
    "not enough information",
    "not enough evidence",
    "cannot be determined",
    "cannot determine",
    "unable to determine",
    "not mentioned",
    "no relevant information",
    "no information",
    "cannot answer",
    "can't answer",
    "unanswerable",
    "unknown",
    "无法确认",
    "依据不足",
    "资料不足",
)


class RetryableLLMError(RuntimeError):
    """Transport-level retryable failure injected by fake clients/tests."""


@dataclass
class RawCall:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost: float = 0.0
    finish_reason: str | None = None
    reasoning_chars: int = 0


@dataclass
class BudgetedCall:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost: float
    attempts: int
    finish_reason: str | None = None
    cached: bool = False
    reasoning_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChatTransport(Protocol):
    def __call__(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        timeout: float,
    ) -> RawCall: ...


class BudgetedLLM:
    """OpenAI-compatible caller with per-attempt persistent reservation and retry."""

    def __init__(
        self,
        settings: Settings,
        store: StudioStore,
        job_id: str,
        *,
        transport: ChatTransport | None = None,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self.settings = settings
        self.store = store
        self.job_id = job_id
        self.transport = transport
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._rate_lock = threading.Lock()
        self._last_call_started: float | None = None
        self._client: Any = None
        self.calls_this_process = 0

    def _pace(self) -> None:
        """Enforce a minimum start-to-start interval for this job's real calls."""
        if self.min_interval_seconds <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            if self._last_call_started is not None:
                delay = self._last_call_started + self.min_interval_seconds - now
                if delay > 0:
                    self.sleep_fn(delay)
                    now = time.monotonic()
            self._last_call_started = now

    def _openai_transport(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        timeout: float,
    ) -> RawCall:
        if OpenAI is None:
            raise RuntimeError("openai package unavailable")
        if self.settings.offline:
            raise RuntimeError("RQS_OFFLINE 已开启，拒绝真实网络调用")
        if self._client is None:
            self._client = OpenAI(
                api_key=self.settings.require_api_key(),
                base_url=self.settings.base_url,
                timeout=timeout,
                max_retries=0,
            )
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise RetryableLLMError("provider response has no choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) or ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        finish_reason = getattr(choices[0], "finish_reason", None)
        reasoning_chars = len(getattr(message, "reasoning_content", None) or "")
        return RawCall(
            content=content,
            model=str(getattr(response, "model", None) or model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
            estimated_cost=self.settings.estimated_cost(prompt_tokens, completion_tokens),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            reasoning_chars=reasoning_chars,
        )

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        if isinstance(exc, RetryableLLMError):
            return True
        retry_types = tuple(
            t for t in (RateLimitError, APITimeoutError, APIConnectionError) if isinstance(t, type)
        )
        if retry_types and isinstance(exc, retry_types):
            return True
        if isinstance(APIStatusError, type) and isinstance(exc, APIStatusError):
            return int(getattr(exc, "status_code", 0)) in RETRYABLE_STATUS
        return False

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 320,
        json_mode: bool = True,
        timeout: float = 90.0,
    ) -> BudgetedCall:
        model = model or self.settings.model
        transport = self.transport or self._openai_transport
        # Conservative character-based prompt estimate; actual usage from the
        # provider settles it, failed/unknown attempts keep the reservation.
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        worst_tokens = math.ceil(prompt_chars / 2.0) + 400 + int(max_tokens)
        last_error: BaseException | None = None
        for attempt in range(1, self.max_retries + 2):
            self._pace()
            reservation = self.store.reserve_attempt(self.job_id, stage, worst_tokens)
            try:
                raw = transport(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    timeout=timeout,
                )
            except (BudgetExceeded, JobCancelled):
                raise
            except Exception as exc:  # record failed attempt, redact, maybe retry
                last_error = exc
                safe = redact(f"{type(exc).__name__}: {exc}", self.settings)
                self.store.fail_attempt(reservation, safe)
                if attempt <= self.max_retries and self._is_retryable(exc):
                    self.store.add_event(
                        self.job_id,
                        "llm_retry",
                        f"{stage} 第 {attempt} 次调用失败，将重试：{safe[:180]}",
                        level="warning",
                    )
                    self.sleep_fn(min(2 ** (attempt - 1), 8))
                    continue
                raise StudioError(f"真实模型调用失败（{stage}）：{safe}") from None
            self.store.settle_attempt(
                reservation,
                prompt_tokens=raw.prompt_tokens,
                completion_tokens=raw.completion_tokens,
                estimated_cost=raw.estimated_cost,
            )
            self.calls_this_process += 1
            return BudgetedCall(
                content=raw.content,
                model=raw.model,
                prompt_tokens=raw.prompt_tokens,
                completion_tokens=raw.completion_tokens,
                latency_ms=raw.latency_ms,
                estimated_cost=raw.estimated_cost,
                attempts=attempt,
                finish_reason=raw.finish_reason,
                reasoning_chars=raw.reasoning_chars,
            )
        safe = redact(str(last_error or "unknown"), self.settings)
        raise StudioError(f"真实模型调用失败：{safe}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def select_cases(
    *,
    scope: str = "e2e_160",
    ids: Sequence[str] | None = None,
    queries: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return a deterministic scope; never consult model outputs or alter split."""
    manifest = manifest or load_manifest()
    queries = queries or load_public_queries(load_public_corpus())
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope: {scope}")
    by_id = {q["id"]: q for q in queries}
    if scope == "ids":
        ordered_ids = list(dict.fromkeys(ids or []))
        if not ordered_ids:
            raise ValueError("scope=ids 时必须提供至少一个用例 ID")
        unknown = [x for x in ordered_ids if x not in by_id]
        if unknown:
            raise ValueError(f"未知用例 ID: {unknown[:5]}")
        return [by_id[x] for x in ordered_ids]
    if scope == "e2e_160":
        return [q for q in queries if manifest["queries"][q["id"]]["e2e_eval"]]
    # Smoke/dev scopes deliberately use only the dev split, never held-out e2e rows.
    per_type = 1 if scope == "smoke_4" else 2
    selected: list[dict[str, Any]] = []
    for qtype in sorted({q["question_type"] for q in queries}):
        group = [
            q for q in queries if q["question_type"] == qtype and manifest["queries"][q["id"]]["split"] == "dev"
        ]
        group.sort(key=lambda q: q["id"])
        selected.extend(group[:per_type])
    return sorted(selected, key=lambda q: q["id"])


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    # Keep moderately sized passages; truncation is explicit and deterministic.
    return [p.strip()[:1800] for p in parts if len(p.strip()) >= 20]


def _stem_for_sentence_ranking(token: str) -> str:
    """Very light English suffix normalization used only for sentence overlap.

    Document retrieval remains the unchanged public BM25 word-token baseline.
    """
    t = token
    if len(t) > 3:
        if t.endswith("ies") and len(t) > 4:
            t = t[:-3] + "y"
        elif t.endswith("ing") and len(t) > 4:
            t = t[:-3]
        elif t.endswith("ed") and len(t) > 3:
            t = t[:-2]
        elif t.endswith("es") and len(t) > 4:
            t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        if len(t) > 3 and t.endswith("e"):
            t = t[:-1]
    return t


def _stemmed_tokens(text: str) -> list[str]:
    return [_stem_for_sentence_ranking(t) for t in tokenize_en(text)]


def build_idf_weights(docs: Sequence[Any]) -> dict[str, float]:
    """Corpus document-frequency weights used only to rank sentences inside retrieved docs."""
    n = max(1, len(docs))
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(_stemmed_tokens((doc.title or "") + " " + (doc.body or ""))))
    return {tok: math.log((n + 1.0) / (count + 1.0)) + 1.0 for tok, count in df.items()}


def build_evidence_passages(
    query: str,
    ranking: Sequence[tuple[str, float]],
    docs_by_id: dict[str, Any],
    *,
    max_passages: int = 12,
    max_per_doc: int = 4,
    max_total_chars: int = 18000,
    idf_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Select sentences using ONLY the query and retrieved documents.

    Gold evidence/facts are deliberately not parameters of this function.
    """
    q_counts = Counter(_stemmed_tokens(query))
    candidates: list[tuple[float, int, int, str, list[str]]] = []
    doc_meta: dict[int, dict[str, Any]] = {}
    for rank, (doc_id, retrieval_score) in enumerate(ranking, start=1):
        if len(doc_meta) >= max_passages:
            break
        doc = docs_by_id.get(doc_id)
        if doc is None:
            continue
        doc_idx = len(doc_meta)
        doc_meta[doc_idx] = {
            "doc_id": doc_id, "rank": rank, "retrieval_score": retrieval_score,
            "title": doc.title, "source": doc.source, "published_at": doc.published_at, "url": doc.url,
        }
        title_stems = set(_stemmed_tokens(doc.title or ""))
        for idx, sent in enumerate(_sentences(doc.body)):
            stoks = Counter(_stemmed_tokens(sent))
            weighted = 0.0
            matched: list[str] = []
            for tok, qcount in q_counts.items():
                tf = stoks.get(tok, 0)
                if tf:
                    weight = float((idf_weights or {}).get(tok, 1.0))
                    # Once a document is retrieved, tokens repeated in its title
                    # identify the document rather than the answer-bearing sentence.
                    title_factor = 0.12 if tok in title_stems else 1.0
                    weighted += weight * title_factor * (tf / (tf + 1.2)) * min(2, qcount)
                    matched.append(tok)
            candidates.append((-round(weighted, 8), doc_idx, idx, sent, matched))

    passages: list[dict[str, Any]] = []
    used_chars = 0
    per_doc_used: Counter[int] = Counter()
    # Global sentence relevance ranking with a per-document diversity cap. This
    # keeps several informative sentences from a gold-likely retrieved document
    # instead of forcing equal quota slots from irrelevant top-ranked documents.
    candidates.sort(key=lambda row: (row[0], doc_meta[row[1]]["rank"], row[2]))
    for neg_weighted, doc_idx, idx, text, matched in candidates:
        if len(passages) >= max_passages:
            break
        if per_doc_used[doc_idx] >= max_per_doc or used_chars + len(text) > max_total_chars:
            continue
        meta = doc_meta[doc_idx]
        per_doc_used[doc_idx] += 1
        used_chars += len(text)
        passages.append(
            {
                "passage_id": f"P{len(passages) + 1}",
                "doc_id": meta["doc_id"],
                "doc_rank": meta.get("rank"),
                "retrieval_score": meta.get("retrieval_score"),
                "title": meta.get("title", ""),
                "source": meta.get("source"),
                "published_at": meta.get("published_at"),
                "url": meta.get("url"),
                "text": text,
                "sentence_index": idx,
                "query_overlap_tokens": len(matched),
                "matched_stems_for_diagnostic": matched,
                "sentence_query_weight": -neg_weighted,
            }
        )
    return passages


def _context_text(passages: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{p['passage_id']}] {p.get('title') or p['doc_id']} | {p.get('published_at') or 'date unknown'} | {p.get('source') or 'source unknown'}\n{p['text']}"
        for p in passages
    )


def build_generation_messages(query: str, passages: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    user = (
        "<question>\n"
        + query
        + "\n</question>\n\n<evidence>\n"
        + _context_text(passages)
        + "\n</evidence>\n\nReturn the required JSON object now."
    )
    return [{"role": "system", "content": GENERATION_SYSTEM}, {"role": "user", "content": user}]


def _strip_json_fence(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text.strip()


def parse_generation(content: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(_strip_json_fence(content))
        if not isinstance(data, dict):
            return None, "JSON root is not an object"
        answer = data.get("answer")
        refused = data.get("refused")
        claims_raw = data.get("claims")
        if not isinstance(answer, str):
            return None, "answer must be a string"
        if not isinstance(refused, bool):
            return None, "refused must be a boolean"
        if not isinstance(claims_raw, list):
            return None, "claims must be an array"
        claims: list[dict[str, Any]] = []
        for i, claim in enumerate(claims_raw):
            if not isinstance(claim, dict):
                return None, f"claims[{i}] must be an object"
            text = claim.get("text")
            pids = claim.get("passage_ids")
            if not isinstance(text, str) or not text.strip():
                return None, f"claims[{i}].text must be non-empty string"
            if not isinstance(pids, list) or not all(isinstance(x, str) for x in pids):
                return None, f"claims[{i}].passage_ids must be an array of strings"
            claims.append({"text": text.strip(), "passage_ids": [x.strip() for x in pids if x.strip()]})
        if not refused and not answer.strip():
            return None, "non-refused answer must be non-empty"
        return {"answer": answer.strip(), "refused": refused, "claims": claims}, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _normalize_label(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    value = re.sub(r"^[\s\"'`*_]+", "", value)
    match = re.match(r"(yes|no)\b|(yes|no)(?=$|[^a-z])", value)
    if match:
        return match.group(1) or match.group(2)
    # Common equivalent formats only; do not fuzzy-match open-ended answers.
    compact = re.sub(r"[\s.!?:;,_-]+", "", value)
    if compact in {"true", "affirmative", "correct", "是", "对"}:
        return "yes"
    if compact in {"false", "negative", "incorrect", "否", "不", "不是"}:
        return "no"
    return value


def gold_closed_label(case: dict[str, Any]) -> str | None:
    if not case.get("answerable"):
        return None
    value = _normalize_label(str(case.get("answer", case.get("gold_answer")) or ""))
    return value if value in {"yes", "no"} else None


def predicted_closed_label(answer: str) -> str | None:
    value = _normalize_label(answer)
    return value if value in {"yes", "no"} else None


def looks_like_insufficient(answer: str, refused_flag: bool = False) -> bool:
    if refused_flag:
        return True
    text = unicodedata.normalize("NFKC", str(answer or "")).strip().lower()
    compact = re.sub(r"[\s*_`\"']+", " ", text).strip()
    return any(p in compact for p in INSUFFICIENT_PATTERNS)


def check_citations(generation: dict[str, Any], passages: Sequence[dict[str, Any]], answerable: bool) -> dict[str, Any]:
    valid_ids = {p["passage_id"] for p in passages}
    refused = looks_like_insufficient(generation.get("answer", ""), bool(generation.get("refused")))
    claims = generation.get("claims") or []
    claim_checks: list[dict[str, Any]] = []
    for i, claim in enumerate(claims):
        ids = list(claim.get("passage_ids") or [])
        invalid = [x for x in ids if x not in valid_ids]
        claim_checks.append({"index": i, "passage_ids": ids, "valid": bool(ids) and not invalid, "invalid_ids": invalid})
    if not answerable:
        ok = refused and not claims
        return {"score": 1.0 if ok else 0.0, "applicable": True, "refused": refused, "claims": claim_checks, "reason": "null_query：正确拒答且不附会引用。" if ok else "null_query：拒答不干净或附带了 claim/引用。"}
    if refused:
        return {"score": 0.0, "applicable": True, "refused": True, "claims": claim_checks, "reason": "可回答问题被拒答，无有效引用。"}
    ok = bool(claim_checks) and all(c["valid"] for c in claim_checks)
    invalid_ids = sorted({x for c in claim_checks for x in c["invalid_ids"]})
    return {"score": 1.0 if ok else 0.0, "applicable": True, "refused": False, "claims": claim_checks, "invalid_ids": invalid_ids, "reason": "所有 claim 均给出上下文内 passage 编号。" if ok else ("回答未给出 claim/passage 引用。" if not claim_checks else f"存在空引用或无效 passage 编号：{invalid_ids}")}


def build_judge_messages(case: dict[str, Any], generation: dict[str, Any], passages: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    gold_facts = [str(e.get("fact") or "") for e in (case.get("evidence") or []) if e.get("fact")]
    payload = {
        "question": case.get("query", ""),
        "gold_answer": case.get("answer", ""),
        "gold_reference_facts_for_disambiguation_only": gold_facts,
        "candidate_answer": generation.get("answer", ""),
        "candidate_claims": [
            {"index": i, "text": c.get("text", ""), "claimed_passage_ids": c.get("passage_ids", [])}
            for i, c in enumerate(generation.get("claims") or [])
        ],
        "candidate_evidence": [
            {
                "passage_id": p["passage_id"], "title": p.get("title"),
                "source": p.get("source"), "published_at": p.get("published_at"), "text": p["text"],
            }
            for p in passages
        ],
    }
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_judge(content: str, claim_count: int) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(_strip_json_fence(content))
        if not isinstance(data, dict):
            return None, "judge JSON root is not an object"
        correct = data.get("answer_correct")
        supported = data.get("claims_supported")
        rationale = data.get("rationale", "")
        if not isinstance(correct, bool):
            return None, "judge answer_correct must be boolean"
        if not isinstance(supported, list) or not all(isinstance(x, bool) for x in supported):
            return None, "judge claims_supported must be boolean array"
        if len(supported) != claim_count:
            return None, f"judge claims_supported length {len(supported)} != candidate claim count {claim_count}"
        return {"answer_correct": correct, "claims_supported": supported, "rationale": str(rationale)[:1000], "all_claims_supported": all(supported)}, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _mean(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _wilson_like_bootstrap(flags: Sequence[bool], *, seed: int = 20261216, resamples: int = 2000) -> list[float] | None:
    flags = [bool(x) for x in flags]
    n = len(flags)
    if n == 0:
        return None
    rng = random.Random(seed)
    means = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = means[int(0.025 * (resamples - 1))]
    hi = means[int(0.975 * (resamples - 1))]
    return [round(lo, 6), round(hi, 6)]


def _rate(flags: Sequence[bool]) -> dict[str, Any]:
    n = len(flags)
    k = sum(1 for x in flags if x)
    return {"n": n, "numerator": k, "denominator": n, "rate": _mean(k, n), "bootstrap95CI": _wilson_like_bootstrap(flags)}


def judge_result_for(case: dict[str, Any], generation: dict[str, Any], passages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pure grading projection; supplies deterministic checks + optional judge."""
    answerable = bool(case["answerable"])
    refused = looks_like_insufficient(generation.get("answer", ""), bool(generation.get("refused")))
    citations = check_citations(generation, passages, answerable)
    judge = generation.get("_judge") or case.get("_judge")
    closed_gold = gold_closed_label(case)
    if not answerable:
        return {
            "abstention_correct": refused,
            "false_abstention": None,
            "answer_correct": None,
            "answer_correct_method": "not_applicable_null_query",
            "grounded_all_claims": None,
            "citation": citations,
            "closed_form": False,
        }
    if closed_gold is not None:
        pred = predicted_closed_label(generation.get("answer", ""))
        answer_correct = (not refused) and pred == closed_gold
        method = "deterministic_yes_no_normalization"
        closed_form = True
    else:
        closed_form = False
        method = "deepseek_flash_llm_judge_same_model"
        if refused or not isinstance(judge, dict) or judge.get("judge_error"):
            answer_correct = False
        else:
            answer_correct = bool(judge.get("answer_correct"))
    grounded = None
    if not refused and citations["score"] == 1.0 and isinstance(judge, dict) and not judge.get("judge_error"):
        supported = judge.get("claims_supported")
        grounded = (
            isinstance(supported, list)
            and bool(supported)
            and all(supported)
            and len(supported) == len(generation.get("claims") or [])
        )
    return {
        "abstention_correct": None,
        "false_abstention": refused,
        "answer_correct": bool(answer_correct),
        "answer_correct_method": method,
        "grounded_all_claims": grounded,
        "citation": citations,
        "closed_form": closed_form,
        "gold_closed_label": closed_gold,
        "predicted_closed_label": predicted_closed_label(generation.get("answer", "")) if closed_gold is not None else None,
    }


def summarize_e2e(
    results: Sequence[dict[str, Any]], *, usage: dict[str, Any] | None = None, protocol: str = CONFIG_NAME
) -> dict[str, Any]:
    usable = [r for r in results if isinstance(r, dict) and r.get("id")]
    valid = [r for r in usable if r.get("generation") and not r.get("error")]
    null_rows = [r for r in valid if not r.get("answerable")]
    answerable_rows = [r for r in valid if r.get("answerable")]
    parsed_answerable_rows = [r for r in answerable_rows if not r.get("parse_error")]
    projections = {r["id"]: r.get("grading") or judge_result_for(r, r["generation"], r.get("passages") or []) for r in valid}

    def flags(rows: list[dict[str, Any]], key: str, method: str | None = None) -> list[bool]:
        out: list[bool] = []
        for row in rows:
            g = projections[row["id"]]
            if method is not None and g.get("answer_correct_method") != method:
                continue
            value = g.get(key)
            if value is not None:
                out.append(bool(value))
        return out

    answerable_total = sum(1 for r in usable if r.get("answerable"))
    null_total = sum(1 for r in usable if not r.get("answerable"))
    errors = [r for r in usable if r.get("error") or not r.get("generation")]
    schema_ok = sum(1 for r in valid if not r.get("parse_error"))
    truncated = sum(1 for r in valid if str((r.get("generation") or {}).get("finish_reason") or "").lower() == "length")

    # Strict accuracy denominators include generation failures/refusals as not correct.
    closed_all = [r for r in valid if gold_closed_label(r) is not None]
    closed_all_flags = [bool(projections[r["id"]].get("answer_correct")) for r in closed_all]
    open_rows = [r for r in valid if r.get("answerable") and gold_closed_label(r) is None]
    open_flags = [bool(projections[r["id"]].get("answer_correct")) for r in open_rows]

    by_type: dict[str, Any] = {}
    for qtype in sorted({r.get("question_type", "unknown") for r in usable}):
        rows = [r for r in valid if r.get("question_type") == qtype]
        entry: dict[str, Any] = {"valid_generations": len(rows), "total": sum(1 for r in usable if r.get("question_type") == qtype)}
        if qtype == "null_query":
            entry["abstain_recall"] = _rate(flags(rows, "abstention_correct"))
        else:
            entry["false_abstention"] = _rate(flags(rows, "false_abstention"))
            entry["answer_correct"] = _rate([bool(projections[r["id"]].get("answer_correct")) for r in rows])
            entry["citation_valid"] = _rate([bool((projections[r["id"]].get("citation") or {}).get("score")) for r in rows])
        by_type[qtype] = entry

    judge_errors = sum(1 for r in valid if isinstance(r.get("_judge"), dict) and r["_judge"].get("judge_error"))
    grounded_flags = [g["grounded_all_claims"] for g in projections.values() if g.get("grounded_all_claims") is not None]
    answered_answerable = [r for r in answerable_rows if not looks_like_insufficient(r["generation"].get("answer", ""), r["generation"].get("refused", False))]
    summary = {
        "schema_version": "1.0",
        "protocol": protocol,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample": {
            "total": len(usable),
            "answerable_total": answerable_total,
            "null_total": null_total,
            "by_type": dict(sorted({t: sum(1 for r in usable if r.get("question_type") == t) for t in {r.get("question_type", "unknown") for r in usable}}.items())),
        },
        "generation": {
            "responses_received": len(valid),
            "valid_outputs": schema_ok,
            "parse_or_schema_failures": len(valid) - schema_ok,
            "errors": len(errors),
            "completion_rate": _mean(len(valid), len(usable)),
            "schema_valid": schema_ok,
            "schema_valid_rate_within_responses": _mean(schema_ok, len(valid)),
            # Retained as an alias for the already-published v1 report/UI.
            "schema_valid_rate_within_valid": _mean(schema_ok, len(valid)),
            "finish_reason_length_count": truncated,
        },
        "abstention": {
            "null_abstain_recall": _rate([bool(projections[r["id"]].get("abstention_correct")) for r in null_rows]),
            "answerable_false_abstention": _rate([bool(projections[r["id"]].get("false_abstention")) for r in answerable_rows]),
        },
        "answer_correctness": {
            "closed_form_deterministic": _rate(closed_all_flags),
            "open_ended_same_model_llm_judge": _rate(open_flags),
            "note": "All rates use the fixed applicable valid-generation denominator; refused/error rows count as not correct. Judge errors count as not correct and are reported separately.",
        },
        "judge": {
            "model": "same configured judge model; see run metadata",
            "invoked": sum(1 for r in valid if r.get("_judge") is not None),
            "errors": judge_errors,
            "open_ended_flags_include_errors_as_incorrect": len(open_flags) - sum(1 for x in open_flags if x),
        },
        "citation_validity_deterministic": _rate([bool((projections[r["id"]].get("citation") or {}).get("score")) for r in parsed_answerable_rows if not bool(projections[r["id"]].get("false_abstention"))]),
        "citation_validity_all_answerable_including_refusal_and_errors": _rate([bool((projections[r["id"]].get("citation") or {}).get("score")) for r in valid if r.get("answerable")]),
        "groundedness_llm_judged": {
            **_rate([bool(x) for x in grounded_flags]),
            "evaluated_claims": len(grounded_flags),
            "note": "Only valid, non-refused answers with syntactically valid citations are judged; unevaluated failures are not counted as grounded.",
        },
        "by_type": by_type,
    }
    if usage is not None:
        summary["usage"] = usage
    return summary


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_multihop_e2e(
    job_id: str,
    store: StudioStore,
    *,
    settings: Settings | None = None,
    llm: BudgetedLLM | None = None,
) -> dict[str, Any]:
    """Execute/resume one persistent e2e job. Raises BudgetExceeded/JobCancelled."""
    settings = settings or get_settings()
    job = store.get_job(job_id)
    if job["kind"] != "multihop_e2e":
        raise StudioError(f"任务类型不是 multihop_e2e：{job['kind']}")
    params = job.get("params") or {}
    scope = str(params.get("scope") or "e2e_160")
    variant_name = str(params.get("variant") or "v1")
    if variant_name not in E2E_VARIANTS:
        raise StudioError(f"未知评测版本：{variant_name}")
    variant = E2E_VARIANTS[variant_name]
    docs = load_public_corpus()
    queries = load_public_queries(docs)
    manifest = load_manifest()
    cases = select_cases(scope=scope, ids=params.get("ids"), queries=queries, manifest=manifest)
    if not cases:
        raise StudioError("所选范围没有用例")
    docs_by_id = {d.doc_id: d for d in docs}
    retriever = PublicBM25Retriever(docs)
    idf_weights = build_idf_weights(docs)
    store.set_total_items(job_id, len(cases))
    if llm is None:
        llm = BudgetedLLM(
            settings, store, job_id,
            max_retries=int(params.get("max_retries", 2)),
            min_interval_seconds=float(params.get("min_call_interval_seconds", 0.0)),
        )
    store.add_event(
        job_id,
        "run_started",
        f"开始/续跑 {scope}：{len(cases)} 条；模型 {settings.model}；预算 {job['max_network_calls']} 次调用/{job['max_total_tokens']} token",
        data={"scope": scope, "n": len(cases), "config": variant["protocol"], "variant": variant_name},
    )

    results: list[dict[str, Any]] = []
    for case in cases:
        if store.is_cancel_requested(job_id):
            raise JobCancelled("用户取消任务")
        key = case["id"]
        existing = store.get_item(job_id, key, "generated")
        if existing is not None:
            existing.pop("_item_status", None)
            results.append(existing)
            continue
        ranking = retriever.search(case["query"], k=5)
        passages = build_evidence_passages(case["query"], ranking, docs_by_id, idf_weights=idf_weights)
        messages = build_generation_messages(case["query"], passages)
        row: dict[str, Any] = {
            "id": key,
            "query": case["query"],
            "question_type": case["question_type"],
            "answerable": bool(case["answerable"]),
            "gold_answer": case.get("answer", ""),
            "retrieval": {
                "k": 5,
                "top_doc_ids": [d for d, _ in ranking],
                "scores": [{"doc_id": d, "score": s} for d, s in ranking],
                "gold_doc_ids_for_diagnostic_only": list(case.get("expected_doc_ids") or []),
            },
            "passages": passages,
            "generation": None,
            "parse_error": None,
            "error": None,
        }
        try:
            call = llm.chat(
                messages,
                stage="generate",
                model=settings.model,
                temperature=0.0,
                max_tokens=int(variant["generation_max_tokens"]),
                json_mode=True,
            )
            parsed, parse_error = parse_generation(call.content)
            row["raw_response"] = call.content
            row["generation"] = {
                **(parsed or {}),
                "raw_content": call.content,
                "parsed": parsed is not None,
                "parse_error": parse_error,
                "model": call.model,
                "prompt_tokens": call.prompt_tokens,
                "completion_tokens": call.completion_tokens,
                "latency_ms": call.latency_ms,
                "attempts": call.attempts,
                "finish_reason": call.finish_reason,
                "reasoning_chars": call.reasoning_chars,
                "llm_cached": False,
            }
            row["parse_error"] = parse_error
            status = "completed"
        except (BudgetExceeded, JobCancelled):
            raise
        except Exception as exc:
            safe = redact(f"{type(exc).__name__}: {exc}", settings)[:800]
            row["error"] = safe
            status = "failed"
        row["effective_refused"] = None
        if row["generation"] is not None and row["parse_error"] is None:
            row["effective_refused"] = looks_like_insufficient(row["generation"].get("answer", ""), bool(row["generation"].get("refused")))
        store.save_item(job_id, key, "generated", row, status=status)
        store.add_event(
            job_id,
            "case_generation_done",
            f"{key} 生成{'失败' if status == 'failed' else ('格式失败' if row['parse_error'] else '成功')}",
            level="warning" if status == "failed" or row["parse_error"] else "info",
            data={"case_id": key, "stage": "generated", "parse_error": row["parse_error"]},
        )
        results.append({**row})
        store.heartbeat(job_id, str(job.get("worker_id") or "")) if job.get("worker_id") else None

    # Grading stage is resumable independently from generation.
    for row in results:
        if store.is_cancel_requested(job_id):
            raise JobCancelled("用户取消任务")
        if row.get("error") or not row.get("generation") or row.get("parse_error") is not None:
            continue
        if not row.get("answerable"):
            continue
        gen = row["generation"]
        refused = looks_like_insufficient(gen.get("answer", ""), bool(gen.get("refused")))
        if refused:
            continue  # deterministic false-abstention failure; no judge call needed
        key = row["id"]
        existing_judge = store.get_item(job_id, key, "judged")
        if existing_judge is None:
            case = next(c for c in cases if c["id"] == key)
            messages = build_judge_messages(case, gen, row.get("passages") or [])
            judge_payload: dict[str, Any] = {"stage_status": "ok"}
            stage_status = "completed"
            try:
                call = llm.chat(
                    messages,
                    stage="judge",
                    model=settings.effective_judge_model,
                    temperature=0.0,
                    max_tokens=int(variant["judge_max_tokens"]),
                    json_mode=True,
                )
                parsed, jerr = parse_judge(call.content, len(gen.get("claims") or []))
                judge_payload.update(
                    {
                        "parsed": parsed,
                        "judge_error": jerr,
                        "raw_content": call.content,
                        "model": call.model,
                        "prompt_tokens": call.prompt_tokens,
                        "completion_tokens": call.completion_tokens,
                        "latency_ms": call.latency_ms,
                        "finish_reason": call.finish_reason,
                        "reasoning_chars": call.reasoning_chars,
                    }
                )
                if jerr is not None:
                    judge_payload["stage_status"] = "format_error"
            except (BudgetExceeded, JobCancelled):
                raise
            except Exception as exc:
                safe = redact(f"{type(exc).__name__}: {exc}", settings)[:800]
                judge_payload.update({"judge_error": safe, "stage_status": "api_error", "raw_content": None})
                stage_status = "failed"
            store.save_item(job_id, key, "judged", judge_payload, status=stage_status)
            existing_judge = judge_payload
        else:
            existing_judge.pop("_item_status", None)
        parsed_judge = existing_judge.get("parsed") if isinstance(existing_judge.get("parsed"), dict) else None
        row["_judge"] = {**existing_judge, **(parsed_judge or {})} if parsed_judge else dict(existing_judge)
        row["_judge"].pop("parsed", None)
        store.add_event(
            job_id,
            "case_judged",
            f"{key} 裁判{'完成' if parsed_judge else '失败'}",
            level="info" if parsed_judge else "warning",
            data={"case_id": key, "stage": "judged"},
        )

    usage = store.usage(job_id)
    summary = summarize_e2e(results, usage=usage, protocol=str(variant["protocol"]))
    output_path = params.get("output_path")
    report = {
        "schema_version": "1.0",
        "job_id": job_id,
        "protocol": variant["protocol"],
        "variant": variant_name,
        "run_metadata": {
            "created_at_utc": _now(),
            "model": settings.model,
            "judge_model": settings.effective_judge_model,
            "temperature": 0.0,
            "variant": variant_name,
            "variant_note": "v1.1 is an exploratory output-budget-only revision after observing v1 truncation; not a replacement for v1",
            "max_tokens": int(variant["generation_max_tokens"]),
            "judge_max_tokens": int(variant["judge_max_tokens"]),
            "retrieval": "PublicBM25Retriever title_weight=1, top_k=5",
            "evidence_policy": "top-5 BM25 docs; query-only global sentence ranking with corpus IDF, light stemming and title discount; max 4/doc, 12 total, 18000 chars; gold never enters generation prompt",
            "scope": scope,
            "baseline_or_candidate": "single preregistered strict-grounded pipeline; no retrieval improvement claimed",
            "manifest_sha256": _sha256(MANIFEST_PATH),
            "corpus_sha256": _sha256(DOCS_PATH),
            "queries_sha256": _sha256(QUERIES_PATH),
            "generation_prompt_sha256": hashlib.sha256(GENERATION_SYSTEM.encode()).hexdigest(),
            "judge_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM.encode()).hexdigest(),
            "judge_nature": "same-model deepseek-flash LLM judge, not independent human annotation",
            "budget": {
                "max_network_calls": job["max_network_calls"], "max_total_tokens": job["max_total_tokens"],
                "min_call_interval_seconds": float(params.get("min_call_interval_seconds", 0.0)),
                "pricing_configured": bool(settings.input_cost_per_million or settings.output_cost_per_million),
            },
        },
        "summary": summary,
        "results": results,
    }
    if output_path:
        out = Path(output_path)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, out)
    return report


def create_e2e_job(
    store: StudioStore,
    *,
    scope: str = "smoke_4",
    ids: Sequence[str] | None = None,
    max_network_calls: int = 40,
    max_total_tokens: int = 200_000,
    idempotency_key: str | None = None,
    output_path: str | None = None,
    max_retries: int = 2,
    min_call_interval_seconds: float = 0.5,
    variant: str = "v1.1",
) -> dict[str, Any]:
    if scope not in SCOPES:
        raise ValueError(f"不支持的评测范围：{scope}")
    if not (1 <= int(max_network_calls) <= 400):
        raise ValueError("max_network_calls 必须在 1-400 之间")
    if not (1 <= int(max_total_tokens) <= 2_000_000):
        raise ValueError("max_total_tokens 必须在 1-2000000 之间")
    if not 0.0 <= float(min_call_interval_seconds) <= 5.0:
        raise ValueError("min_call_interval_seconds 必须在 0-5 之间")
    if variant not in E2E_VARIANTS:
        raise ValueError(f"不支持的评测版本：{variant}")
    params: dict[str, Any] = {
        "scope": scope, "config": E2E_VARIANTS[variant]["protocol"], "variant": variant,
        "generation_max_tokens": E2E_VARIANTS[variant]["generation_max_tokens"],
        "judge_max_tokens": E2E_VARIANTS[variant]["judge_max_tokens"],
        "max_retries": max(0, min(int(max_retries), 3)),
        "min_call_interval_seconds": float(min_call_interval_seconds),
    }
    if scope == "ids":
        if not ids:
            raise ValueError("scope=ids 时必须提供 ids")
        params["ids"] = list(ids)
    if output_path:
        # Only project-relative or absolute local report paths; never sent to model.
        params["output_path"] = str(output_path)
    return store.create_job(
        kind="multihop_e2e",
        params=params,
        max_network_calls=int(max_network_calls),
        max_total_tokens=int(max_total_tokens),
        idempotency_key=idempotency_key,
        total_items=0,
    )


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    u = s.get("usage") or {}
    is_v11 = report.get("variant") == "v1.1" or "v1_1" in str(report.get("protocol") or "")
    lines = [
        "# MultiHop-RAG 真实 RAG 端到端评测 v1.1（输出预算修订版）" if is_v11 else "# MultiHop-RAG 真实 RAG 端到端评测 v1",
        "",
        f"> 模型：`{report['run_metadata']['model']}`；样本：已冻结 `e2e_eval` / dev 冒烟范围见元数据；单套预注册 strict-grounded 流程。",
        *([
            ">",
            "> **性质：看过v1的16条截断后、用户批准的探索性工程修订复跑；仅将生成max_tokens 1200→2400、同模型裁判1600→3200，其余提示/检索/证据/样本不变。不是独立confirmatory test，不替代并保留v1全部分项结果与失败。**",
        ] if is_v11 else []),
        "",
        "## 结果总览（分母固定，失败保留）",
        "",
        f"- 样本总数：{s['sample']['total']}（可答 {s['sample']['answerable_total']}，null {s['sample']['null_total']}）",
        f"- 收到模型响应：{s['generation']['responses_received']}；API 错误：{s['generation']['errors']}；schema 合法输出：{s['generation']['valid_outputs']}（合法率 {s['generation']['schema_valid_rate_within_responses']}）；解析/格式失败：{s['generation']['parse_or_schema_failures']}，其中 finish_reason=length 截断：{s['generation']['finish_reason_length_count']}",
        f"- null 正确拒答率：{s['abstention']['null_abstain_recall']['numerator']}/{s['abstention']['null_abstain_recall']['denominator']} = {s['abstention']['null_abstain_recall']['rate']}",
        f"- 可答误拒答率：{s['abstention']['answerable_false_abstention']['numerator']}/{s['abstention']['answerable_false_abstention']['denominator']} = {s['abstention']['answerable_false_abstention']['rate']}",
        f"- 闭式 Yes/No 规则准确率：{s['answer_correctness']['closed_form_deterministic']['numerator']}/{s['answer_correctness']['closed_form_deterministic']['denominator']} = {s['answer_correctness']['closed_form_deterministic']['rate']}；bootstrap95CI={s['answer_correctness']['closed_form_deterministic']['bootstrap95CI']}",
        f"- 开放题同模型裁判准确率（裁判错误/误拒答计未答对）：{s['answer_correctness']['open_ended_same_model_llm_judge']['numerator']}/{s['answer_correctness']['open_ended_same_model_llm_judge']['denominator']} = {s['answer_correctness']['open_ended_same_model_llm_judge']['rate']}；bootstrap95CI={s['answer_correctness']['open_ended_same_model_llm_judge']['bootstrap95CI']}",
        f"- 引用编号规则通过率（仅 schema 合法且未拒答的可答题）：{s['citation_validity_deterministic']['numerator']}/{s['citation_validity_deterministic']['denominator']} = {s['citation_validity_deterministic']['rate']}；全120可答（拒答/格式失败计未通过）：{s['citation_validity_all_answerable_including_refusal_and_errors']['numerator']}/{s['citation_validity_all_answerable_including_refusal_and_errors']['denominator']} = {s['citation_validity_all_answerable_including_refusal_and_errors']['rate']}",
        f"- LLM 裁判逐 claim 支持率（仅可评分子集）：{s['groundedness_llm_judged']['numerator']}/{s['groundedness_llm_judged']['denominator']} = {s['groundedness_llm_judged']['rate']}；裁判调用 {s['judge']['invoked']}，错误 {s['judge']['errors']}",
        f"- 用量：结算 token {u.get('total_tokens')}（输入 {u.get('prompt_tokens')} / 输出 {u.get('completion_tokens')}），网络尝试 {u.get('attempts')}，失败未知尝试 {u.get('failed_unknown_attempts')}，预算占用 {u.get('committed_tokens')} token；金额未配置不报告。",
        "",
        "## 分题型",
        "",
        "| 题型 | n | 正确拒答/误拒答 | 答案正确（固定分母） | 引用合法（固定分母；拒答/格式失败计未通过） |",
        "|---|---:|---|---|---|",
    ]
    for qtype, e in s["by_type"].items():
        if qtype == "null_query":
            ab = e.get("abstain_recall", {})
            lines.append(f"| {qtype} | {e['total']} | {ab.get('numerator')}/{ab.get('denominator')} ({ab.get('rate')}) | N/A | N/A |")
        else:
            ac = e.get("answer_correct", {})
            ci = e.get("citation_valid", {})
            fa = e.get("false_abstention", {})
            lines.append(f"| {qtype} | {e['total']} | 误拒答 {fa.get('numerator')}/{fa.get('denominator')} | {ac.get('numerator')}/{ac.get('denominator')} ({ac.get('rate')}) | {ci.get('numerator')}/{ci.get('denominator')} ({ci.get('rate')}) |")
    lines += [
        "",
        "## 诚实解读边界",
        "",
        "- 这是单次真实运行，不是多次重复稳定性结论；temperature=0 也不保证供应商端确定性。",
        "- 闭式题只用透明的 Yes/No 规范化；开放题与逐 claim groundedness 使用同模型 `deepseek-flash` 裁判，存在自偏好/裁判噪声，不是独立人工金标。",
        "- 引用编号合法只说明编号在本次证据中；是否有依据以单独列出的 LLM 裁判结果为准。可评分子集中的通过率不能当作全量失败率为 0。",
        "- 证据按 query 自动抽句，可能漏掉多跳所需事实；原文很长，这是低成本的局部证据策略，并非已解决的检索算法突破。完整失败样本保留在 JSON。",
        "",
    ]
    return "\n".join(lines)
