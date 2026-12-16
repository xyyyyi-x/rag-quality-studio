from __future__ import annotations

import re
import unicodedata
from typing import Any

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

REFUSAL_PHRASES = (
    "无法确认",
    "无法从知识库",
    "未找到相关",
    "没有相关信息",
    "无法回答",
    "无法提供",
    "不能确定",
    "无法根据",
    "未提及",
    "没有提及",
    "没有说明",
    "未说明",
    "未规定",
    "没有规定",
    "未涉及",
    "资料不足",
    "依据不足",
    "无法得知",
    "知识库未",
    "知识库中没有",
    "不存在",
)


def normalize_for_match(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = re.sub(r"[*_`>#\"'“”‘’]", "", text)
    return re.sub(r"\s+", "", text)


def looks_like_refusal(text: str) -> bool:
    normalized = normalize_for_match(text)
    return any(normalize_for_match(p) in normalized for p in REFUSAL_PHRASES)


class _DeterministicMetric(BaseMetric):
    """Base for transparent rule metrics that still implement DeepEval's metric API."""

    metric_key = "rule_metric"
    display_name = "Rule Metric"

    def __init__(self, threshold: float = 1.0, verbose_mode: bool = False, flaky: bool = False):
        self.threshold = float(threshold)
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.async_mode = False
        self.strict_mode = False
        self.include_reason = True
        self.verbose_logs = ""
        self.score = None
        self.reason = ""
        self.success = None
        self.details: dict[str, Any] = {}
        self.evaluation_cost = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.evaluation_model = "deterministic-rules"

    def _evaluate(self, test_case: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        raise NotImplementedError

    def measure(self, test_case: LLMTestCase, _show_indicator: bool = True, _in_component: bool = False) -> float:
        score, reason, details = self._evaluate(test_case)
        self.score = float(max(0.0, min(1.0, score)))
        self.reason = reason
        self.details = details
        self.success = self.is_successful()
        return self.score

    async def a_measure(
        self, test_case: LLMTestCase, _show_indicator: bool = True, _in_component: bool = False
    ) -> float:
        return self.measure(test_case, _show_indicator=_show_indicator, _in_component=_in_component)

    @property
    def __name__(self):
        return self.display_name


class EvidenceRecallMetric(_DeterministicMetric):
    metric_key = "evidence_recall_at_k"
    display_name = "Evidence Recall@K"

    def _evaluate(self, tc: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        md = tc.metadata or {}
        expected = list(dict.fromkeys(md.get("expected_chunks", [])))
        got = list(dict.fromkeys(md.get("retrieved_chunk_ids", [])))
        if not expected:
            return 0.0, "该用例没有证据章节标注（不适用）。", {"applicable": False}
        hit = [c for c in expected if c in got]
        missing = [c for c in expected if c not in got]
        reciprocal = 0.0
        for rank, chunk_id in enumerate(got, start=1):
            if chunk_id in expected:
                reciprocal = 1.0 / rank
                break
        return (
            len(hit) / len(expected),
            f"命中{len(hit)}/{len(expected)}个标准证据章节；首个命中MRR={reciprocal:.3f}；缺失={missing}",
            {"applicable": True, "hit": hit, "missing": missing, "reciprocal_rank": reciprocal},
        )


class CitationValidityMetric(_DeterministicMetric):
    metric_key = "citation_validity"
    display_name = "Citation Validity"

    def _evaluate(self, tc: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        md = tc.metadata or {}
        citations = [str(c).strip() for c in md.get("citations", []) if str(c).strip()]
        available = set(md.get("retrieved_chunk_ids", []))
        answerable = bool(md.get("answerable", True))
        if not answerable:
            effective_refusal = bool(md.get("refused", False)) or looks_like_refusal(tc.actual_output or "")
            ok = effective_refusal and not citations
            if ok:
                reason = "不可回答问题：已拒答，且未附会无关引用。"
            elif effective_refusal:
                reason = f"已拒答却仍给出{citations}，可能让用户误以为这些片段支持了问题。"
            else:
                reason = "不可回答问题未拒答，引用不能视为有效。"
            return (1.0 if ok else 0.0, reason, {"applicable": True, "valid": [], "invalid": citations, "empty": not citations, "refusal_citation_hygiene": True})
        if not citations:
            return 0.0, "回答未给出任何可核验的chunk_id引用。", {"applicable": True, "valid": [], "invalid": [], "empty": True}
        valid = [c for c in citations if c in available]
        invalid = [c for c in citations if c not in available]
        score = len(valid) / len(citations)
        reason = f"引用有效{len(valid)}/{len(citations)}；无效或不在本次检索上下文的引用={invalid}"
        return score, reason, {"applicable": True, "valid": valid, "invalid": invalid, "empty": False}


class ExpectedFactCoverageMetric(_DeterministicMetric):
    metric_key = "expected_fact_coverage"
    display_name = "Expected Fact Coverage"

    def _evaluate(self, tc: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        md = tc.metadata or {}
        groups = md.get("required_facts", []) or []
        if not groups:
            return 0.0, "该用例没有必含事实组（不适用）。", {"applicable": False}
        answer = normalize_for_match(tc.actual_output or "")
        hits: list[int] = []
        missing_groups: list[list[str]] = []
        for i, alternatives in enumerate(groups):
            if any(normalize_for_match(alt) in answer for alt in alternatives):
                hits.append(i)
            else:
                missing_groups.append(list(alternatives))
        score = len(hits) / len(groups)
        return (
            score,
            f"必含事实命中{len(hits)}/{len(groups)}组；未命中组={missing_groups}",
            {"applicable": True, "hit_groups": hits, "missing_groups": missing_groups},
        )


class RefusalCorrectnessMetric(_DeterministicMetric):
    metric_key = "refusal_correctness"
    display_name = "Refusal Correctness"

    def _evaluate(self, tc: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        md = tc.metadata or {}
        answerable = bool(md.get("answerable", True))
        flag = bool(md.get("refused", False))
        phrase = looks_like_refusal(tc.actual_output or "")
        effective_refusal = flag or phrase
        if not answerable:
            ok = effective_refusal
            reason = "不可回答问题：正确拒答/说明无法确认。" if ok else "不可回答问题：未拒答，可能产生无依据回答。"
        else:
            ok = (not effective_refusal) and bool((tc.actual_output or "").strip())
            reason = "可回答问题：正常回答且未误拒答。" if ok else "可回答问题：被错误拒答或答案为空。"
        return (
            1.0 if ok else 0.0,
            reason,
            {"applicable": True, "answerable": answerable, "structured_refused": flag, "refusal_phrase": phrase, "effective_refusal": effective_refusal},
        )


class SchemaValidityMetric(_DeterministicMetric):
    metric_key = "schema_validity"
    display_name = "Output Schema Validity"

    def _evaluate(self, tc: LLMTestCase) -> tuple[float, str, dict[str, Any]]:
        md = tc.metadata or {}
        ok = bool(md.get("schema_valid", False))
        err = md.get("parse_error")
        return (1.0 if ok else 0.0, "结构化输出符合schema。" if ok else f"结构化输出解析失败：{err}", {"applicable": True, "parse_error": err})


CUSTOM_METRIC_SPECS: dict[str, tuple[type[_DeterministicMetric], float]] = {
    "evidence_recall_at_k": (EvidenceRecallMetric, 1.0),
    "citation_validity": (CitationValidityMetric, 1.0),
    "expected_fact_coverage": (ExpectedFactCoverageMetric, 1.0),
    "refusal_correctness": (RefusalCorrectnessMetric, 1.0),
    "schema_validity": (SchemaValidityMetric, 1.0),
}


def build_custom_metrics() -> dict[str, _DeterministicMetric]:
    return {key: cls(threshold=threshold) for key, (cls, threshold) in CUSTOM_METRIC_SPECS.items()}


def applicable_metric_keys(answerable: bool) -> list[str]:
    keys = ["refusal_correctness", "schema_validity", "citation_validity"]
    if answerable:
        keys.extend(["evidence_recall_at_k", "expected_fact_coverage"])
    return keys
