"""RAG Quality Studio web app: saved-run console + persistent interactive jobs.

The legacy ``/`` snapshot console and its read-side APIs remain read-only. The
``/studio`` interactive surface queues real jobs; a background worker (started
by :func:`main` or the lifespan test/server path) executes them with a durable
SQLite store and budget ledger.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from . import __version__
from .config import ROOT as PROJECT_ROOT
from .gate import METRIC_LABELS, compare_runs, evaluate_gate
from .multihop_e2e import E2E_VARIANTS, SCOPES, create_e2e_job, judge_result_for, render_markdown, summarize_e2e
from .report import case_issues
from .studio_store import (
    BudgetExceeded,
    GateConflict,
    JobNotFound,
    StudioError,
    StudioStore,
)
from .studio_worker import start_background_worker

logger = logging.getLogger(__name__)

RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,80}")
CASE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
STUDIO_HTML = STATIC_DIR / "studio.html"
JOB_ID_PATTERN = re.compile(r"job-[a-f0-9]{16}")


class BundleRequest(BaseModel):
    """Optional selectors for one read-only dashboard payload."""

    baseline: str = "baseline"
    candidate: str = "candidate"
    theme: str | None = Field(default=None, max_length=64)


class CreateJobRequest(BaseModel):
    kind: str = "multihop_e2e"
    scope: str = "smoke_4"
    ids: list[str] | None = Field(default=None, max_length=200)
    max_network_calls: int = Field(default=40, ge=1, le=400)
    max_total_tokens: int = Field(default=200_000, ge=1, le=2_000_000)
    max_retries: int = Field(default=2, ge=0, le=3)
    min_call_interval_seconds: float = Field(default=0.5, ge=0.0, le=5.0)
    variant: str = "v1.1"
    idempotency_key: str | None = Field(default=None, max_length=120)


class GateUpdateRequest(BaseModel):
    config: dict[str, Any]
    expected_version: int = Field(ge=0)
    note: str = Field(default="", max_length=200)


def _validate_gate_config(config: dict[str, Any]) -> dict[str, Any]:
    allowed_top = {"absolute_min", "max_drop_vs_baseline", "description"}
    if not isinstance(config, dict) or set(config) - allowed_top:
        raise HTTPException(status_code=422, detail="门禁配置只能包含 absolute_min、max_drop_vs_baseline、description")
    abs_min = config.get("absolute_min")
    drops = config.get("max_drop_vs_baseline")
    if not isinstance(abs_min, dict) or not abs_min or not isinstance(drops, dict):
        raise HTTPException(status_code=422, detail="absolute_min 需为非空对象，max_drop_vs_baseline 需为对象")
    description = config.get("description", "")
    if not isinstance(description, str) or len(description) > 500:
        raise HTTPException(status_code=422, detail="description 必须为不超过500字的字符串")
    clean: dict[str, Any] = {"description": description, "absolute_min": {}, "max_drop_vs_baseline": {}}
    for group_name, group in (("absolute_min", abs_min), ("max_drop_vs_baseline", drops)):
        if len(group) > len(METRIC_LABELS):
            raise HTTPException(status_code=422, detail=f"{group_name} 项目过多")
        for key, value in group.items():
            if key not in METRIC_LABELS:
                raise HTTPException(status_code=422, detail=f"未知门禁指标：{key}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise HTTPException(status_code=422, detail=f"{key} 的阈值必须是有限数值")
            if not 0.0 <= float(value) <= 1.0:
                raise HTTPException(status_code=422, detail=f"{key} 的阈值必须在 0 到 1 之间")
            clean[group_name][key] = float(value)
    return clean


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _as_int(value: Any, default: int = 0) -> int:
    return int(value) if _is_number(value) else default


def _as_number(value: Any) -> float | None:
    return float(value) if _is_number(value) else None


def _reject_json_constant(token: str) -> Any:
    # Python's json module accepts NaN/Infinity by default; those are not valid
    # JSON and can break response serialization. Treat them as corrupt input.
    raise ValueError(f"unsupported JSON constant: {token}")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh, parse_constant=_reject_json_constant)


def _validate_run_name(name: str) -> str:
    if not isinstance(name, str) or not RUN_NAME_PATTERN.fullmatch(name):
        raise HTTPException(
            status_code=400,
            detail="运行名称不合法：仅允许字母、数字、下划线和连字符（最长 80 位）",
        )
    return name


def _validate_case_id(case_id: str) -> str:
    if not isinstance(case_id, str) or not CASE_ID_PATTERN.fullmatch(case_id):
        raise HTTPException(
            status_code=400,
            detail="用例 ID 不合法：仅允许字母、数字、下划线和连字符（最长 128 位）",
        )
    return case_id


def _is_run_document(doc: Any) -> bool:
    """Recognize a real run document while staying open to future schema versions."""

    if not isinstance(doc, dict):
        return False
    meta = doc.get("run_metadata")
    return (
        "schema_version" in doc
        and isinstance(meta, dict)
        and isinstance(meta.get("version_name"), str)
        and bool(meta["version_name"].strip())
        and isinstance(doc.get("summary"), dict)
        and isinstance(doc.get("results"), list)
    )


def _run_summary(name: str, doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc["run_metadata"]
    summary = doc["summary"]
    results = doc["results"]
    raw_version = meta.get("config_version") or meta.get("version") or ""
    version = (
        str(raw_version)
        if isinstance(raw_version, (str, int, float)) and not isinstance(raw_version, bool)
        else ""
    )
    created_at = meta.get("created_at_utc") or meta.get("created_at")
    elapsed = _as_number(meta.get("elapsed_seconds"))
    model = meta.get("model")
    judge = meta.get("judge_model")
    description = meta.get("config_description")
    dataset_version = meta.get("dataset_version")
    prompt_style = meta.get("prompt_style")
    return {
        "name": name,
        "version": version,
        "version_name": meta.get("version_name", name),
        "description": description if isinstance(description, str) else "",
        "completed": _as_int(summary.get("completed")),
        "total": _as_int(summary.get("total"), len(results)),
        "errors": _as_int(summary.get("errors")),
        "model": model if isinstance(model, str) else None,
        "judge": judge if isinstance(judge, str) else None,
        "created_at": created_at if isinstance(created_at, str) else None,
        "elapsed": elapsed,
        "finished": bool(meta.get("completed")),
        "dataset_version": dataset_version if isinstance(dataset_version, str) else None,
        "prompt_style": prompt_style if isinstance(prompt_style, str) else None,
        "answerable_total": _as_int(summary.get("answerable_total")),
        "answerable_completed": _as_int(summary.get("answerable_completed")),
        "unanswerable_total": _as_int(summary.get("unanswerable_total")),
        "unanswerable_completed": _as_int(summary.get("unanswerable_completed")),
        "native_metrics_enabled": bool(
            meta.get("native_metrics_enabled", bool(meta.get("native_metrics")))
        ),
        "cached_generations": _as_int(summary.get("cached_generations")),
    }


def _scan_runs(runs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return valid run summaries and safe skip reasons for unusable files."""

    summaries: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    try:
        root = runs_dir.resolve()
        if not runs_dir.is_dir():
            return summaries, skipped
        paths = sorted(runs_dir.glob("*.json"), key=lambda item: item.name.lower())
    except OSError:
        return summaries, skipped

    for path in paths:
        filename = path.name[:160]
        if not RUN_NAME_PATTERN.fullmatch(path.stem):
            skipped.append({"file": filename, "reason": "invalid_name"})
            continue
        try:
            if not path.is_file():
                skipped.append({"file": filename, "reason": "not_a_file"})
                continue
            if path.resolve().parent != root:
                skipped.append({"file": filename, "reason": "invalid_location"})
                continue
        except OSError:
            skipped.append({"file": filename, "reason": "unreadable"})
            continue
        try:
            doc = _read_json(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RecursionError):
            skipped.append({"file": filename, "reason": "invalid_json"})
            continue
        if not _is_run_document(doc):
            skipped.append({"file": filename, "reason": "not_a_run"})
            continue
        summaries.append(_run_summary(path.stem, doc))
    return summaries, skipped


def _safe_case_issues(result: dict[str, Any]) -> list[str]:
    try:
        issues = case_issues(result)
    except Exception:  # malformed evidence must not take down the whole console
        issues = ["用例指标格式异常，无法判定通过状态"]
    if not isinstance(issues, list):
        issues = [str(issues)]
    else:
        issues = [str(item) for item in issues]
    if not result.get("error") and result.get("generation") is None:
        issues.append("缺少生成结果")
    return issues


def _case_scores(result: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    scores: dict[str, dict[str, float | None]] = {"custom": {}, "native": {}}
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        return scores
    for category in ("custom", "native"):
        group = metrics.get(category)
        if not isinstance(group, dict):
            continue
        for key, metric in group.items():
            if isinstance(key, str) and isinstance(metric, dict):
                scores[category][key] = _as_number(metric.get("score"))
    return scores


def _light_case(result: dict[str, Any]) -> dict[str, Any]:
    issues = _safe_case_issues(result)
    generation = result.get("generation")
    refused = (
        generation.get("refused")
        if isinstance(generation, dict) and isinstance(generation.get("refused"), bool)
        else None
    )
    return {
        "id": result["id"],
        "question": result.get("question") if isinstance(result.get("question"), str) else "",
        "answerable": bool(result.get("answerable")),
        "category": result.get("category") if isinstance(result.get("category"), str) else "",
        "difficulty": result.get("difficulty") if isinstance(result.get("difficulty"), str) else "",
        "passed": not issues,
        "issue_count": len(issues),
        "scores": _case_scores(result),
        "refused": refused,
    }


def _cases_payload(doc: dict[str, Any]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    skipped_cases = 0
    for result in doc["results"]:
        if not isinstance(result, dict):
            skipped_cases += 1
            continue
        case_id = result.get("id")
        if not isinstance(case_id, str) or not CASE_ID_PATTERN.fullmatch(case_id):
            skipped_cases += 1
            continue
        cases.append(_light_case(result))
    return {"cases": cases, "case_count": len(cases), "skipped_cases": skipped_cases}


def _run_payload(name: str, doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "schema_version": doc.get("schema_version"),
        "run_metadata": doc["run_metadata"],
        "summary": doc["summary"],
        **_cases_payload(doc),
    }


def create_app(
    reports_dir: Path | str | None = None,
    root: Path | str | None = None,
    db_path: Path | str | None = None,
    start_worker: bool = False,
    worker_lease_seconds: float = 30.0,
    worker_executor: Any = None,
) -> FastAPI:
    """Build the console app.

    ``reports_dir`` points at the directory that contains ``runs/``. When it is
    omitted, ``root/reports`` is used; ``root`` also locates a custom
    ``configs/gate.json``. Without either argument the project defaults apply.
    """

    project_root = Path(root).expanduser().resolve() if root is not None else PROJECT_ROOT
    reports_root = (
        Path(reports_dir).expanduser().resolve() if reports_dir is not None else project_root / "reports"
    )
    runs_dir = reports_root / "runs"
    resolved_db = (
        Path(db_path).expanduser().resolve()
        if db_path is not None
        else project_root / "runtime" / "studio.sqlite"
    )
    store = StudioStore(resolved_db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        thread = None
        stop_event = None
        if start_worker:
            thread, stop_event, _worker = start_background_worker(
                store, lease_seconds=worker_lease_seconds, executor=worker_executor
            )
        try:
            yield
        finally:
            if stop_event is not None:
                stop_event.set()
            if thread is not None:
                thread.join(timeout=3.0)

    app = FastAPI(
        title="RAG Quality Studio Web Console",
        version=__version__,
        description="RAG评测控制台：/ 读取已保存快照；/studio 持久化任务可调用真实模型（受预算保护）。",
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def _console_headers(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        if request.url.path in {"/", "/studio"}:
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; font-src 'self'; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'",
            )
        return response

    def _load_run(name: str) -> dict[str, Any]:
        _validate_run_name(name)
        path = runs_dir / f"{name}.json"
        try:
            if not path.is_file():
                raise HTTPException(status_code=404, detail=f"运行结果不存在：{name}")
            if path.resolve().parent != runs_dir.resolve():
                raise HTTPException(status_code=404, detail=f"运行结果不存在：{name}")
            doc = _read_json(path)
        except HTTPException:
            raise
        except (OSError, UnicodeError, ValueError, RecursionError) as exc:
            logger.info("Run %s is unreadable: %s", name, type(exc).__name__)
            raise HTTPException(
                status_code=422, detail=f"运行结果损坏或不可读取：{name}"
            ) from exc
        if not _is_run_document(doc):
            raise HTTPException(status_code=422, detail=f"文件不是本项目的运行结果：{name}")
        return doc

    def _load_pair(baseline: str, candidate: str) -> tuple[dict[str, Any], dict[str, Any]]:
        _validate_run_name(baseline)
        _validate_run_name(candidate)
        return _load_run(baseline), _load_run(candidate)

    def _read_gate_config() -> dict[str, Any] | None:
        candidates = [project_root / "configs" / "gate.json"]
        if project_root != PROJECT_ROOT:
            candidates.append(PROJECT_ROOT / "configs" / "gate.json")
        for path in candidates:
            if not path.is_file():
                continue
            try:
                config = _read_json(path)
            except (OSError, UnicodeError, ValueError, RecursionError) as exc:
                logger.warning("Gate config is unreadable: %s", type(exc).__name__)
                raise HTTPException(
                    status_code=503, detail="门禁配置文件损坏或不可读取，无法计算门禁结果"
                ) from exc
            if not isinstance(config, dict):
                raise HTTPException(status_code=503, detail="门禁配置格式无效，无法计算门禁结果")
            return config
        return None

    def _effective_gate() -> dict[str, Any]:
        default = _read_gate_config() or {}
        current = store.get_gate(default)
        return current

    def _compute_gate(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
        config = _effective_gate().get("config") or None
        try:
            if config is None:
                return evaluate_gate(baseline, candidate)
            return evaluate_gate(baseline, candidate, config)
        except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            logger.warning("Gate evaluation failed: %s", type(exc).__name__)
            raise HTTPException(
                status_code=503, detail="门禁配置或运行指标格式无效，无法计算门禁结果"
            ) from exc

    def _compute_comparison(
        baseline: dict[str, Any], candidate: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            return compare_runs(baseline, candidate)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            logger.warning("Comparison failed: %s", type(exc).__name__)
            raise HTTPException(
                status_code=422, detail="运行指标格式异常，无法计算对比结果"
            ) from exc

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        try:
            markup = INDEX_HTML.read_text(encoding="utf-8")
        except OSError as exc:
            logger.error("Console static page is missing: %s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="控制台静态页面缺失") from exc
        return HTMLResponse(markup)

    @app.get("/studio", response_class=HTMLResponse, include_in_schema=False)
    def studio_page() -> HTMLResponse:
        try:
            markup = STUDIO_HTML.read_text(encoding="utf-8")
        except OSError as exc:
            logger.error("Studio static page is missing: %s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="交互任务中心静态页面缺失") from exc
        return HTMLResponse(markup)

    def _job_payload(job: dict[str, Any]) -> dict[str, Any]:
        return {**job, "usage": store.usage(job["id"])}

    def _valid_job_id(job_id: str) -> str:
        if not JOB_ID_PATTERN.fullmatch(job_id):
            raise HTTPException(status_code=404, detail="任务不存在")
        return job_id

    def _export_report(job: dict[str, Any]) -> dict[str, Any]:
        generated = store.list_items(job["id"], stage="generated")
        judged_items = {
            item["item_key"]: item["result"] for item in store.list_items(job["id"], stage="judged")
        }
        results: list[dict[str, Any]] = []
        for item in generated:
            row = dict(item["result"])
            row.pop("_item_status", None)
            judge_raw = judged_items.get(item["item_key"])
            if isinstance(judge_raw, dict):
                parsed = judge_raw.get("parsed") if isinstance(judge_raw.get("parsed"), dict) else None
                merged = {**judge_raw, **(parsed or {})}
                merged.pop("parsed", None)
                merged.pop("_item_status", None)
                row["_judge"] = merged
            results.append(row)
        results.sort(key=lambda r: str(r.get("id", "")))
        usage = store.usage(job["id"])
        saved = job.get("result") if isinstance(job.get("result"), dict) else {}
        if job["status"] == "succeeded" and isinstance(saved.get("summary"), dict):
            summary = saved["summary"]
        else:
            summary = summarize_e2e(results, usage=usage)
        metadata = saved.get("run_metadata") if isinstance(saved.get("run_metadata"), dict) else None
        if not metadata:
            metadata = {
                "created_at_utc": job["created_at"],
                "model": None,
                "judge_model": None,
                "scope": job.get("params", {}).get("scope"),
                "note": "partial export from a non-succeeded job",
            }
        return {
            "schema_version": "1.0",
            "job_id": job["id"],
            "protocol": "grounded_multihop_v1",
            "status": job["status"],
            "run_metadata": metadata,
            "summary": summary,
            "results": results,
        }

    def _report_csv(report: dict[str, Any]) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        fields = [
            "id", "question_type", "answerable", "gold_answer", "answer", "refused",
            "effective_refused", "parse_error", "error", "answer_correct", "answer_correct_method",
            "closed_label_match", "citation_valid", "grounded_all_claims", "judge_answer_correct",
            "judge_rationale", "generation_finish_reason", "generation_prompt_tokens",
            "generation_completion_tokens", "judge_prompt_tokens", "judge_completion_tokens",
        ]
        writer.writerow(fields)
        for row in report.get("results", []):
            gen = row.get("generation") if isinstance(row.get("generation"), dict) else {}
            judge = row.get("_judge") if isinstance(row.get("_judge"), dict) else {}
            grading = judge_result_for(row, gen, row.get("passages") or []) if gen and not row.get("error") else {}
            writer.writerow([
                row.get("id", ""), row.get("question_type", ""), row.get("answerable", ""),
                row.get("gold_answer", ""), gen.get("answer", ""), gen.get("refused", ""),
                row.get("effective_refused", ""), row.get("parse_error") or "", row.get("error") or "",
                grading.get("answer_correct", ""), grading.get("answer_correct_method", ""),
                (grading.get("predicted_closed_label") == grading.get("gold_closed_label")) if grading.get("closed_form") else "",
                (grading.get("citation") or {}).get("score", ""), grading.get("grounded_all_claims", ""),
                judge.get("answer_correct", judge.get("judge_error", "")), judge.get("rationale", ""),
                gen.get("finish_reason", ""), gen.get("prompt_tokens", ""), gen.get("completion_tokens", ""),
                judge.get("prompt_tokens", ""), judge.get("completion_tokens", ""),
            ])
        return buffer.getvalue()

    @app.get("/api/studio/gate")
    def studio_get_gate() -> dict[str, Any]:
        return _effective_gate()

    @app.put("/api/studio/gate")
    def studio_put_gate(payload: GateUpdateRequest) -> dict[str, Any]:
        clean = _validate_gate_config(payload.config)
        try:
            return store.save_gate(clean, payload.expected_version, payload.note)
        except GateConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/studio/gate/history")
    def studio_gate_history() -> dict[str, Any]:
        return {"history": store.gate_history()}

    @app.post("/api/studio/jobs", status_code=201)
    def studio_create_job(payload: CreateJobRequest) -> dict[str, Any]:
        if payload.kind != "multihop_e2e":
            raise HTTPException(status_code=422, detail="当前交互任务仅支持 multihop_e2e 真实端到端评测")
        if payload.scope not in SCOPES:
            raise HTTPException(status_code=422, detail=f"scope 必须是 {sorted(SCOPES)} 之一")
        if payload.variant not in E2E_VARIANTS:
            raise HTTPException(status_code=422, detail=f"variant 必须是 {sorted(E2E_VARIANTS)} 之一")
        if payload.scope == "ids" and not payload.ids:
            raise HTTPException(status_code=422, detail="scope=ids 时必须提供 ids")
        if payload.ids and any(not re.fullmatch(r"MH-Q\d{4}", item) for item in payload.ids):
            raise HTTPException(status_code=422, detail="ids 只允许形如 MH-Q0115 的用例编号")
        try:
            job = create_e2e_job(
                store,
                scope=payload.scope,
                ids=payload.ids,
                max_network_calls=payload.max_network_calls,
                max_total_tokens=payload.max_total_tokens,
                idempotency_key=payload.idempotency_key,
                max_retries=payload.max_retries,
                min_call_interval_seconds=payload.min_call_interval_seconds,
                variant=payload.variant,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _job_payload(job)

    @app.get("/api/studio/jobs")
    def studio_list_jobs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"jobs": [_job_payload(job) for job in store.list_jobs(limit)]}

    @app.get("/api/studio/jobs/{job_id}")
    def studio_get_job(job_id: str) -> dict[str, Any]:
        _valid_job_id(job_id)
        try:
            job = store.get_job(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        return {"job": _job_payload(job), "events": store.list_events(job_id)}

    @app.get("/api/studio/jobs/{job_id}/items")
    def studio_job_items(job_id: str, stage: str | None = Query(default=None, pattern="^(generated|judged)$")) -> dict[str, Any]:
        _valid_job_id(job_id)
        try:
            store.get_job(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        return {"items": store.list_items(job_id, stage=stage), "job_id": job_id}

    @app.post("/api/studio/jobs/{job_id}/cancel")
    def studio_cancel_job(job_id: str) -> dict[str, Any]:
        _valid_job_id(job_id)
        try:
            return _job_payload(store.request_cancel(job_id))
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        except StudioError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/studio/jobs/{job_id}/resume")
    def studio_resume_job(job_id: str) -> dict[str, Any]:
        _valid_job_id(job_id)
        try:
            return _job_payload(store.resume_job(job_id))
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        except StudioError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/studio/jobs/{job_id}/export")
    def studio_export_job(job_id: str, format: str = Query(default="json", pattern="^(json|csv|markdown)$")) -> Response:
        _valid_job_id(job_id)
        try:
            job = store.get_job(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc
        report = _export_report(job)
        if format == "csv":
            return Response(
                content=_report_csv(report), media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="rqs-{job_id}.csv"'},
            )
        if format == "markdown":
            return Response(
                content=render_markdown(report), media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="rqs-{job_id}.md"'},
            )
        return Response(
            content=json.dumps(report, ensure_ascii=False, indent=1), media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="rqs-{job_id}.json"'},
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        runs, skipped = _scan_runs(runs_dir)
        return {
            "status": "ok",
            "version": __version__,
            "read_only": True,
            "stats": {
                "available_runs": len(runs),
                "skipped_files": len(skipped),
                "total_files": len(runs) + len(skipped),
            },
        }

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        runs, skipped = _scan_runs(runs_dir)
        return {"runs": runs, "skipped": skipped}

    @app.get("/api/runs/{name}")
    def get_run(name: str) -> dict[str, Any]:
        _validate_run_name(name)
        doc = _load_run(name)
        return _run_payload(name, doc)

    @app.get("/api/runs/{name}/cases/{case_id}")
    def get_case(name: str, case_id: str) -> dict[str, Any]:
        _validate_run_name(name)
        _validate_case_id(case_id)
        doc = _load_run(name)
        found: dict[str, Any] | None = None
        for result in doc["results"]:
            if isinstance(result, dict) and result.get("id") == case_id:
                found = result
                break
        if found is None:
            raise HTTPException(status_code=404, detail=f"用例不存在：{case_id}")
        issues = _safe_case_issues(found)
        payload = dict(found)
        payload.update(
            {
                "run": name,
                "passed": not issues,
                "issue_count": len(issues),
                "issues": issues,
                "scores": _case_scores(found),
            }
        )
        return payload

    @app.get("/api/compare")
    def compare(
        baseline: str = Query(default="baseline"),
        candidate: str = Query(default="candidate"),
    ) -> dict[str, Any]:
        base_doc, cand_doc = _load_pair(baseline, candidate)
        return _compute_comparison(base_doc, cand_doc)

    @app.get("/api/gate")
    def gate(
        baseline: str = Query(default="baseline"),
        candidate: str = Query(default="candidate"),
    ) -> dict[str, Any]:
        base_doc, cand_doc = _load_pair(baseline, candidate)
        return _compute_gate(base_doc, cand_doc)

    @app.post("/api/comparison/bundle")
    def comparison_bundle(payload: BundleRequest | None = Body(default=None)) -> dict[str, Any]:
        request = payload or BundleRequest()
        base_doc, cand_doc = _load_pair(request.baseline, request.candidate)
        runs, skipped = _scan_runs(runs_dir)
        return {
            "baseline": _run_payload(request.baseline, base_doc),
            "candidate": _run_payload(request.candidate, cand_doc),
            "comparison": _compute_comparison(base_doc, cand_doc),
            "gate": _compute_gate(base_doc, cand_doc),
            "runs": runs,
            "skipped": skipped,
            "theme": request.theme or "light",
        }

    return app


app = create_app()


def _port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("端口必须是整数") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("端口必须在 1-65535 之间")
    return port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag_quality_studio.webapp",
        description="启动 RAG Quality Studio 本地只读 Web 控制台（不会运行评测或调用模型）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=_port, default=8000, help="监听端口（默认 8000）")
    parser.add_argument("--reports-dir", default=None, help="可选：包含 runs/ 的报告目录")
    parser.add_argument("--root", default=None, help="可选：项目根目录（定位 reports/ 与 configs/）")
    parser.add_argument("--db-path", default=None, help="可选：SQLite 任务库路径（默认 <root>/runtime/studio.sqlite）")
    parser.add_argument("--no-worker", action="store_true", help="只启动 Web/API，不在此进程执行后台任务")
    parser.add_argument("--lease-seconds", type=float, default=30.0, help="worker 任务租约秒数（默认30）")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    import uvicorn

    application = create_app(
        reports_dir=args.reports_dir,
        root=args.root,
        db_path=args.db_path,
        start_worker=not args.no_worker,
        worker_lease_seconds=args.lease_seconds,
    )
    print(f"RAG Quality Studio 只读快照：http://{args.host}:{args.port}/", flush=True)
    print(f"在线交互任务中心：http://{args.host}:{args.port}/studio （worker={'off' if args.no_worker else 'on'}）", flush=True)
    uvicorn.run(application, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
