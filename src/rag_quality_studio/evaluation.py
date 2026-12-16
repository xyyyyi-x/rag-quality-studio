from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT, Settings, get_settings, load_json, load_run_config, redact
from .deepeval_adapter import NATIVE_METRIC_SPECS, DeepSeekFlashEvalModel, evaluate_native_metrics
from .knowledge_base import chunk_documents, load_documents
from .llm import DeepSeekClient
from .metrics import (
    CUSTOM_METRIC_SPECS,
    applicable_metric_keys,
    build_custom_metrics,
    looks_like_refusal,
)
from .model_under_test import RAGSystem

# Must be imported after the adapter's environment setup.
from deepeval.test_case import LLMTestCase


def load_eval_cases(path: Path | str | None = None) -> list[dict[str, Any]]:
    path = Path(path) if path else ROOT / "datasets" / "eval" / "rag_eval_v1.jsonl"
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    if not cases:
        raise ValueError(f"Empty evaluation set: {path}")
    return cases


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return round(float(ordered[lo] * (1 - frac) + ordered[hi] * frac), 2)


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in results if r.get("generation") is not None and not r.get("error")]
    answerable = [r for r in completed if r["answerable"]]
    unanswerable = [r for r in completed if not r["answerable"]]
    custom: dict[str, Any] = {}
    for key in CUSTOM_METRIC_SPECS:
        vals = [r["metrics"]["custom"][key]["score"] for r in completed if key in r["metrics"]["custom"]]
        passed = [r for r in completed if key in r["metrics"]["custom"] and r["metrics"]["custom"][key]["score"] >= r["metrics"]["custom"][key].get("threshold", 1.0)]
        custom[key] = {
            "mean": mean(vals),
            "n": len(vals),
            "passed": len(passed),
            "pass_rate_within_applicable": round(len(passed) / len(vals), 6) if vals else None,
        }
    # MRR is computed from EvidenceRecall details rather than hidden in the mean.
    rr = [
        r["metrics"]["custom"]["evidence_recall_at_k"]["details"]["reciprocal_rank"]
        for r in completed
        if "evidence_recall_at_k" in r["metrics"]["custom"]
        and r["metrics"]["custom"]["evidence_recall_at_k"].get("details", {}).get("applicable")
    ]
    custom["evidence_mrr"] = {"mean": mean(rr), "n": len(rr), "passed": None, "pass_rate_within_applicable": None}
    native: dict[str, Any] = {}
    for key in NATIVE_METRIC_SPECS:
        vals: list[float] = []
        errors = 0
        thresholds: list[float] = []
        for r in completed:
            m = r["metrics"]["native"].get(key)
            if m is None:
                continue
            if m.get("score") is not None:
                vals.append(float(m["score"]))
                thresholds.append(float(m.get("threshold", NATIVE_METRIC_SPECS[key][1])))
            if m.get("error"):
                errors += 1
        native[key] = {
            "mean": mean(vals),
            "n": len(vals),
            "errors": errors,
            "passed": sum(1 for v in vals if v >= NATIVE_METRIC_SPECS[key][1]),
            "pass_rate": round(sum(1 for v in vals if v >= NATIVE_METRIC_SPECS[key][1]) / len(vals), 6) if vals else None,
        }
    newly_generated = [r for r in completed if not r["generation"].get("llm_cached")]
    lat = [r["generation"]["wall_latency_ms"] for r in newly_generated]
    llm_lat = [r["generation"]["llm_latency_ms"] for r in newly_generated if r["generation"].get("llm_latency_ms", 0) > 0]
    prompt_tokens = sum(int(r["generation"].get("prompt_tokens", 0)) for r in completed)
    completion_tokens = sum(int(r["generation"].get("completion_tokens", 0)) for r in completed)
    estimated_cost = sum(float(r["generation"].get("estimated_cost", 0.0)) for r in newly_generated)
    return {
        "total": len(results),
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "answerable_total": sum(1 for r in results if r["answerable"]),
        "answerable_completed": len(answerable),
        "unanswerable_total": sum(1 for r in results if not r["answerable"]),
        "unanswerable_completed": len(unanswerable),
        "custom": custom,
        "native": native,
        "tokens": {"prompt": prompt_tokens, "completion": completion_tokens, "total": prompt_tokens + completion_tokens},
        "estimated_cost_for_new_calls": round(estimated_cost, 6),
        "latency_ms_fresh_only": {
            "n": len(lat),
            "mean_wall": mean(lat),
            "p50_wall": percentile(lat, 0.5),
            "p95_wall": percentile(lat, 0.95),
            "n_llm": len(llm_lat),
            "p50_llm": percentile(llm_lat, 0.5),
            "p95_llm": percentile(llm_lat, 0.95),
        },
        "cached_generations": sum(1 for r in completed if r["generation"].get("llm_cached")),
    }


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_evaluation(
    config_name: str = "baseline",
    *,
    with_native: bool = True,
    native_keys: list[str] | None = None,
    output_name: str | None = None,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    settings: Settings | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    cfg = load_run_config(config_name)
    cases = load_eval_cases()
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["id"] in wanted]
    if limit:
        cases = cases[:limit]
    docs = load_documents(ROOT / "datasets" / "knowledge_base")
    chunks = chunk_documents(docs)
    client = DeepSeekClient(settings)
    system = RAGSystem(chunks, cfg, client, settings)
    judge = DeepSeekFlashEvalModel(settings=settings, model=settings.effective_judge_model) if with_native else None
    selected_native = native_keys or list(NATIVE_METRIC_SPECS)
    invalid_keys = [k for k in selected_native if k not in NATIVE_METRIC_SPECS]
    if invalid_keys:
        raise ValueError(f"Unknown native metrics: {invalid_keys}")
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    out_root = Path(output_dir) if output_dir is not None else ROOT / "reports"
    out_path = out_root / "runs" / f"{output_name or cfg['name']}.json"

    for case in cases:
        base = {k: case.get(k) for k in (
            "id", "question", "answerable", "category", "difficulty", "reference_answer",
            "expected_docs", "expected_chunks", "required_facts", "notes",
        )}
        try:
            gen = system.answer(case["question"])
            metadata = {
                "answerable": bool(case["answerable"]),
                "refused": gen["refused"],
                "citations": gen["citations"],
                "retrieved_chunk_ids": gen["retrieved_chunk_ids"],
                "retrieved_doc_ids": gen["retrieved_doc_ids"],
                "expected_chunks": case.get("expected_chunks", []),
                "expected_docs": case.get("expected_docs", []),
                "required_facts": case.get("required_facts", []),
                "schema_valid": gen["schema_valid"],
                "parse_error": gen.get("parse_error"),
            }
            tc = LLMTestCase(
                input=case["question"],
                actual_output=gen["answer"],
                expected_output=case["reference_answer"] if case["answerable"] else "",
                retrieval_context=[h["text"] for h in gen["retrieved"]],
                metadata=metadata,
            )
            custom_out: dict[str, Any] = {}
            custom_metrics = build_custom_metrics()
            for key in applicable_metric_keys(bool(case["answerable"])):
                metric = custom_metrics[key]
                metric.measure(tc, _show_indicator=False)
                custom_out[key] = {
                    "score": float(metric.score),
                    "success": bool(metric.success),
                    "threshold": metric.threshold,
                    "reason": metric.reason,
                    "details": metric.details,
                }
            native_out: dict[str, Any] = {}
            if judge is not None and case["answerable"]:
                native_out = evaluate_native_metrics(tc, judge, selected_native)
            result = {
                **base,
                "effective_refused": bool(gen["refused"]) or looks_like_refusal(gen["answer"]),
                "generation": gen,
                "metrics": {"custom": custom_out, "native": native_out},
                "error": None,
            }
        except Exception as exc:
            result = {
                **base,
                "effective_refused": None,
                "generation": None,
                "metrics": {"custom": {}, "native": {}},
                "error": redact(f"{type(exc).__name__}: {exc}", settings)[:800],
            }
        results.append(result)
        # periodic checkpoint: useful for long judge runs and crash recovery
        if len(results) % 5 == 0 or len(results) == len(cases):
            partial = {
                "schema_version": "1.0",
                "run_metadata": _run_metadata(cfg, cases, docs, chunks, settings, judge, with_native, selected_native, started, completed=False),
                "summary": summarize_results(results),
                "results": results,
            }
            _atomic_json(out_path, partial)

    elapsed = time.perf_counter() - started
    doc = {
        "schema_version": "1.0",
        "run_metadata": _run_metadata(cfg, cases, docs, chunks, settings, judge, with_native, selected_native, started, completed=True, elapsed_seconds=round(elapsed, 2), client=client),
        "summary": summarize_results(results),
        "results": results,
    }
    _atomic_json(out_path, doc)
    return doc


def _run_metadata(
    cfg: dict[str, Any], cases: list[dict[str, Any]], docs: list, chunks: list, settings: Settings,
    judge: DeepSeekFlashEvalModel | None, with_native: bool, native_keys: list[str], started: float,
    completed: bool, elapsed_seconds: float | None = None, client: DeepSeekClient | None = None,
) -> dict[str, Any]:
    ds_path = ROOT / "datasets" / "eval" / "rag_eval_v1.jsonl"
    try:
        from importlib.metadata import version
        deepeval_version = version("deepeval")
    except Exception:
        deepeval_version = "unknown"
    meta: dict[str, Any] = {
        "version_name": cfg["name"],
        "config_version": cfg.get("version", "v1"),
        "config_description": cfg.get("description", ""),
        "prompt_style": cfg.get("generation", {}).get("prompt_style", "basic"),
        "retrieval": cfg.get("retrieval", {}),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "model": settings.model,
        "judge_model": settings.effective_judge_model if with_native else None,
        "native_metrics_enabled": with_native,
        "native_metrics": native_keys if with_native else [],
        "deepeval_version": deepeval_version,
        "python_version": platform.python_version(),
        "git_commit": git_commit(),
        "dataset_version": "rag_eval_v1",
        "dataset_sha256": file_sha256(ds_path),
        "dataset_cases": len(cases),
        "knowledge_docs": len(docs),
        "knowledge_chunks": len(chunks),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed_seconds,
        "completed": completed,
        "pricing_configured": bool(settings.input_cost_per_million or settings.output_cost_per_million),
    }
    if client is not None:
        meta["generation_client_stats"] = {
            "network_calls": client.network_calls,
            "cache_hits": client.cache_hits,
            "retry_count": client.retry_count,
            "prompt_tokens_new": client.prompt_tokens,
            "completion_tokens_new": client.completion_tokens,
        }
    if judge is not None:
        c = judge.client
        meta["judge_client_stats"] = {
            "network_calls": c.network_calls,
            "cache_hits": c.cache_hits,
            "retry_count": c.retry_count,
            "prompt_tokens_new": c.prompt_tokens,
            "completion_tokens_new": c.completion_tokens,
        }
    return meta


def retry_failed_native_metrics(run_path: Path | str, settings: Settings | None = None) -> dict[str, Any]:
    """Resume ONLY judge calls that failed earlier; preserve original generation evidence/stats.

    Valid judge responses and all generated answers are served from the content cache.
    The new adapter repairs occasional empty/non-JSON judge output with a fresh-key retry.
    """
    settings = settings or get_settings()
    path = Path(run_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    judge = DeepSeekFlashEvalModel(settings=settings, model=settings.effective_judge_model)
    repaired: list[dict[str, Any]] = []
    for r in doc["results"]:
        if not r.get("answerable") or r.get("error") or r.get("generation") is None:
            continue
        bad_keys = [k for k, v in r.get("metrics", {}).get("native", {}).items() if v.get("error")]
        if not bad_keys:
            continue
        gen = r["generation"]
        metadata = {
            "answerable": bool(r["answerable"]),
            "refused": gen["refused"],
            "citations": gen["citations"],
            "retrieved_chunk_ids": gen["retrieved_chunk_ids"],
            "retrieved_doc_ids": gen["retrieved_doc_ids"],
            "expected_chunks": r.get("expected_chunks", []),
            "expected_docs": r.get("expected_docs", []),
            "required_facts": r.get("required_facts", []),
            "schema_valid": gen["schema_valid"],
            "parse_error": gen.get("parse_error"),
        }
        tc = LLMTestCase(
            input=r["question"], actual_output=gen["answer"], expected_output=r["reference_answer"],
            retrieval_context=[h["text"] for h in gen["retrieved"]], metadata=metadata,
        )
        new_results = evaluate_native_metrics(tc, judge, bad_keys)
        for key, value in new_results.items():
            r["metrics"]["native"][key] = value
            repaired.append({"case_id": r["id"], "metric": key, "score": value.get("score"), "error": value.get("error")})
    doc["summary"] = summarize_results(doc["results"])
    history = doc["run_metadata"].setdefault("judge_repair_history", [])
    history.append({
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repaired": repaired,
        "repair_call_stats": {
            "network_calls": judge.client.network_calls, "cache_hits": judge.client.cache_hits,
            "retry_count": judge.client.retry_count, "prompt_tokens_new": judge.client.prompt_tokens,
            "completion_tokens_new": judge.client.completion_tokens,
        },
    })
    _atomic_json(path, doc)
    return {"path": str(path), "repaired": repaired, "summary": doc["summary"]}


def recompute_custom_metrics_from_saved(run_path: Path | str, note: str = "") -> dict[str, Any]:
    """Re-score saved real outputs after an annotation review; no LLM calls or overwriting latency."""
    path = Path(run_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    case_map = {c["id"]: c for c in load_eval_cases()}
    changed: list[str] = []
    for r in doc["results"]:
        case = case_map[r["id"]]
        # Refresh ground-truth fields from the corrected dataset, keep all real outputs.
        for key in ("question", "answerable", "category", "difficulty", "reference_answer", "expected_docs", "expected_chunks", "required_facts", "notes"):
            if r.get(key) != case.get(key):
                if key not in ("notes",):
                    changed.append(r["id"])
                r[key] = case.get(key)
        gen = r.get("generation")
        if not gen or r.get("error"):
            continue
        metadata = {
            "answerable": bool(case["answerable"]), "refused": gen["refused"], "citations": gen["citations"],
            "retrieved_chunk_ids": gen["retrieved_chunk_ids"], "retrieved_doc_ids": gen["retrieved_doc_ids"],
            "expected_chunks": case.get("expected_chunks", []), "expected_docs": case.get("expected_docs", []),
            "required_facts": case.get("required_facts", []), "schema_valid": gen["schema_valid"],
            "parse_error": gen.get("parse_error"),
        }
        tc = LLMTestCase(
            input=case["question"], actual_output=gen["answer"],
            expected_output=case["reference_answer"] if case["answerable"] else "",
            retrieval_context=[h["text"] for h in gen["retrieved"]], metadata=metadata,
        )
        out: dict[str, Any] = {}
        metrics = build_custom_metrics()
        for key in applicable_metric_keys(bool(case["answerable"])):
            m = metrics[key]
            m.measure(tc, _show_indicator=False)
            out[key] = {"score": float(m.score), "success": bool(m.success), "threshold": m.threshold, "reason": m.reason, "details": m.details}
        r["metrics"]["custom"] = out
    doc["summary"] = summarize_results(doc["results"])
    doc["run_metadata"]["dataset_sha256"] = file_sha256(ROOT / "datasets" / "eval" / "rag_eval_v1.jsonl")
    doc["run_metadata"].setdefault("annotation_review_history", []).append({
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "changed_cases": sorted(set(changed)), "note": note,
        "native_metrics_preserved": True,
    })
    _atomic_json(path, doc)
    return {"path": str(path), "changed_cases": sorted(set(changed)), "summary": doc["summary"]}
