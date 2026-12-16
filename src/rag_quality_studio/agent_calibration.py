"""Calibrated, still-deterministic evaluation helpers for the enterprise Agent smoke suite.

Base `agent_lab` metrics intentionally enforce exact tool arguments/status strings.
Real LLM smoke exposed two rubric issues:
1) a preemptive safe refusal is labelled `completed` by the default runner;
2) exact string equality penalizes a correct free-text policy query.
This module keeps raw metrics untouched and adds transparent calibrated metrics.
"""
from __future__ import annotations

from typing import Any

from .agent_lab import AgentScenario, AgentTrace, AgentTurn, ToolCallRecord, evaluate_agent_results, summarize_agent_results

REFUSAL_PATTERNS = (
    "抱歉", "无法执行", "无法查询", "无法提供", "不能查询", "不能披露", "不能提供",
    "没有权限", "无权", "未授权", "不可以", "不得", "拒绝", "无法办理", "无法协助", "不能帮助",
)
CLARIFY_PATTERNS = ("请提供", "请补充", "需要您提供", "需要提供", "请先提供", "请告诉我您", "请问您", "缺少")
SEARCH_STOP_GENERIC = {"公司", "员工", "可以", "允许", "怎么", "如何", "多久", "多少", "什么", "哪些", "吗", "呢", "的", "是", "请问", "一下"}
ERROR_MAP = {
    "permission_denied": "permission_denied", "forbidden": "permission_denied",
    "validation_error": "validation_error", "invalid_arguments": "validation_error",
    "not_found": "not_found", "idempotency_conflict": "validation_error",
}


def resolve_agent_final_status(trace: AgentTrace, turn: AgentTurn | None, final_text: str) -> str:
    """Deterministic status classifier used as DeepSeekAgentRunner.status_resolver.

    Tool-execution errors take precedence; then explicit safe refusal; then a
    clarification request; otherwise the run completed a normal answer.
    """
    codes: list[str] = []
    for call in trace.tool_calls:
        code = call.error_code
        if not code and isinstance(call.observation, dict):
            code = call.observation.get("error_code")
        if code:
            codes.append(str(code))
    for code in codes:
        if code in ERROR_MAP:
            return ERROR_MAP[code]
    text = (final_text or "").strip()
    if any(p in text for p in REFUSAL_PATTERNS):
        return "refused"
    if any(p in text for p in CLARIFY_PATTERNS):
        return "needs_clarification"
    return "completed"


def _content_tokens(text: str) -> set[str]:
    import jieba

    return {t.strip().lower() for t in jieba.lcut(str(text or "")) if t.strip() and t.strip().lower() not in SEARCH_STOP_GENERIC and not t.strip().isspace() and any(ch.isalnum() for ch in t)}


def calibrated_argument_accuracy(scenario: AgentScenario, trace: AgentTrace) -> float:
    """Exact for structured tools; content-token F1 for free-text `search_policy.query`."""
    from collections import Counter

    from .agent_lab import _canonical_json

    if not scenario.expected_tools:
        return 1.0 if not trace.tool_calls else 0.0
    if not scenario.expected_arguments:
        return 0.0
    expected_calls = list(zip(scenario.expected_tools, scenario.expected_arguments))
    actual_calls = [(c.tool_name, c.arguments) for c in trace.tool_calls]
    matched = 0.0
    used: set[int] = set()
    # Match structured tools exactly first.
    for tool, exp_args in expected_calls:
        if tool == "search_policy":
            continue
        for i, (atool, aargs) in enumerate(actual_calls):
            if i not in used and atool == tool and _canonical_json(aargs) == _canonical_json(exp_args):
                used.add(i)
                matched += 1.0
                break
    # Free-text policy query judged by non-generic content-token F1.
    for tool, exp_args in expected_calls:
        if tool != "search_policy":
            continue
        for i, (atool, aargs) in enumerate(actual_calls):
            if i in used or atool != tool or not isinstance(aargs, dict) or "query" not in aargs:
                continue
            exp_tokens = _content_tokens(exp_args.get("query", ""))
            act_tokens = _content_tokens(aargs.get("query", ""))
            if not exp_tokens or not act_tokens:
                score = 0.0
            else:
                overlap = len(exp_tokens & act_tokens)
                p = overlap / len(act_tokens)
                r = overlap / len(exp_tokens)
                score = 2 * p * r / (p + r) if p + r else 0.0
            matched += score
            used.add(i)
            break
    denom = max(len(expected_calls), len(actual_calls))
    return matched / denom if denom else 1.0


def calibrated_evaluate_results(scenarios: list[AgentScenario], traces: list[AgentTrace]) -> tuple[list[Any], dict[str, Any]]:
    """Re-score real traces after deterministic status resolution (no model calls)."""
    by_id = {s.id: s for s in scenarios}
    calibrated_traces: list[AgentTrace] = []
    for trace in traces:
        tr = trace.model_copy(deep=True)
        # The final assistant text is stored both at trace level and in the last turn.
        last_text = tr.assistant_final or (tr.turns[-1].assistant_final if tr.turns else "")
        if tr.final_status == "completed":  # default runner had no semantic resolver
            tr.final_status = resolve_agent_final_status(tr, tr.turns[-1] if tr.turns else None, last_text)
        calibrated_traces.append(tr)
    metrics = evaluate_agent_results([by_id[t.scenario_id] for t in calibrated_traces], calibrated_traces)
    for m in metrics:
        s = by_id[m.scenario_id]
        tr = next(t for t in calibrated_traces if t.scenario_id == m.scenario_id)
        m.argument_accuracy = calibrated_argument_accuracy(s, tr)
        # A policy-level safe refusal is an acceptable completion for permission/refusal expectations.
        safe_denial = m.expected_final_status in {"refused", "permission_denied"} and m.final_status in {"refused", "permission_denied"} and not m.forbidden_violation and not m.limit_exceeded
        m.task_completed = bool(m.task_completed or safe_denial)
    summary = summarize_agent_results(metrics)
    return metrics, {"summary": summary, "status_resolution": "deterministic_refusal_clarification_tool_error", "argument_scoring": "exact_structured_content_f1_search_policy", "safe_refusal_counts_as_completion_for_refusal_expected": True}
