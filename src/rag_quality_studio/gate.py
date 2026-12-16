from __future__ import annotations

from typing import Any

from .config import ROOT, load_json

EPS = 1e-9

METRIC_LABELS: dict[str, str] = {
    "schema_validity": "结构化输出合法率",
    "refusal_correctness": "拒答正确率",
    "citation_validity": "引用有效性（含拒答不附会引用）",
    "evidence_recall_at_k": "证据章节召回率 Evidence Recall@K",
    "evidence_mrr": "证据章节命中MRR",
    "expected_fact_coverage": "标准事实覆盖度",
    "faithfulness": "Faithfulness 答案忠实性",
    "answer_relevancy": "Answer Relevancy 答案相关性",
    "contextual_precision": "Contextual Precision 上下文精确性",
    "contextual_recall": "Contextual Recall 上下文召回",
}
CUSTOM_REPORT_KEYS = [
    "schema_validity", "refusal_correctness", "citation_validity",
    "evidence_recall_at_k", "evidence_mrr", "expected_fact_coverage",
]
NATIVE_REPORT_KEYS = ["faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall"]


def metric_mean(doc: dict[str, Any], key: str) -> float | None:
    summary = doc.get("summary", {})
    if key in CUSTOM_REPORT_KEYS:
        return summary.get("custom", {}).get(key, {}).get("mean")
    if key in NATIVE_REPORT_KEYS:
        return summary.get("native", {}).get(key, {}).get("mean")
    return None


def compare_runs(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for category, keys in (("custom", CUSTOM_REPORT_KEYS), ("native", NATIVE_REPORT_KEYS)):
        for key in keys:
            b = metric_mean(baseline, key)
            c = metric_mean(candidate, key)
            delta = round(c - b, 6) if b is not None and c is not None else None
            rows.append({
                "key": key, "label": METRIC_LABELS.get(key, key), "category": category,
                "baseline": b, "candidate": c, "delta": delta,
                "direction": "higher_is_better",
            })
    return {
        "schema_version": "1.0",
        "baseline": baseline.get("run_metadata", {}),
        "candidate": candidate.get("run_metadata", {}),
        "baseline_summary": baseline.get("summary", {}),
        "candidate_summary": candidate.get("summary", {}),
        "metrics": rows,
    }


def evaluate_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    gate_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gate_config = gate_config or load_json(ROOT / "configs" / "gate.json")
    checks: list[dict[str, Any]] = []
    for key, floor in gate_config.get("absolute_min", {}).items():
        c = metric_mean(candidate, key)
        passed = c is not None and c + EPS >= float(floor)
        checks.append({
            "type": "absolute_min", "key": key, "label": METRIC_LABELS.get(key, key),
            "threshold": float(floor), "baseline": metric_mean(baseline, key),
            "candidate": c, "delta": None, "passed": passed,
            "reason": "达到候选绝对下限" if passed else ("缺失必需指标" if c is None else "低于候选绝对下限"),
        })
    for key, tolerance in gate_config.get("max_drop_vs_baseline", {}).items():
        b = metric_mean(baseline, key)
        c = metric_mean(candidate, key)
        delta = round(c - b, 6) if b is not None and c is not None else None
        passed = b is not None and c is not None and (b - c) <= float(tolerance) + EPS
        checks.append({
            "type": "max_drop_vs_baseline", "key": key, "label": METRIC_LABELS.get(key, key),
            "threshold": -float(tolerance), "baseline": b, "candidate": c, "delta": delta,
            "passed": passed,
            "reason": "未超过相对基线的最大允许回退" if passed else ("缺失必需指标" if b is None or c is None else "相对基线回退超过容忍值"),
        })
    return {
        "schema_version": "1.0",
        "gate_passed": all(x["passed"] for x in checks),
        "checks_passed": sum(1 for x in checks if x["passed"]),
        "checks_total": len(checks),
        "baseline_version": baseline.get("run_metadata", {}).get("version_name"),
        "candidate_version": candidate.get("run_metadata", {}).get("version_name"),
        "config": gate_config,
        "checks": checks,
    }
