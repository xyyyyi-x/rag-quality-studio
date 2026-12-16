from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Any

from .config import ROOT, get_settings, load_json, load_run_config
from .report import write_reports
from .gate import compare_runs, evaluate_gate


def _ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _run_path(name: str) -> Path:
    return ROOT / "reports" / "runs" / f"{name}.json"


def _load_run(name: str) -> dict[str, Any]:
    path = _run_path(name)
    if not path.exists():
        raise FileNotFoundError(f"运行结果不存在：{path}；请先执行 eval --config {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_check_config(args: argparse.Namespace) -> int:
    from .evaluation import load_eval_cases
    from .knowledge_base import chunk_documents, load_documents

    s = get_settings()
    cases = load_eval_cases()
    docs = load_documents(ROOT / "datasets" / "knowledge_base")
    chunks = chunk_documents(docs)
    print("RAG Quality Studio 配置检查")
    print(f"  root: {ROOT}")
    print(f"  API key configured: {'YES' if bool(s.api_key) else 'NO'} (value hidden)")
    print(f"  base_url: {s.base_url}")
    print(f"  model: {s.model}; judge_model: {s.effective_judge_model}; offline: {s.offline}")
    print(f"  docs: {len(docs)}; chunks: {len(chunks)}; eval cases: {len(cases)}")
    print(f"  answerable: {sum(c['answerable'] for c in cases)}; unanswerable: {sum(not c['answerable'] for c in cases)}")
    for name in ("baseline", "candidate"):
        cfg = load_run_config(name)
        print(f"  {name}: strategy={cfg['retrieval']['strategy']} top_k={cfg['retrieval']['top_k']} prompt={cfg['generation']['prompt_style']}")
    gate_cfg = load_json(ROOT / "configs" / "gate.json")
    print(f"  gate: {len(gate_cfg.get('absolute_min', {}))} absolute floors, {len(gate_cfg.get('max_drop_vs_baseline', {}))} regression tolerances")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation import run_evaluation

    native_keys = None
    if args.native_metrics:
        native_keys = [x.strip() for x in args.native_metrics.split(",") if x.strip()]
    doc = run_evaluation(
        args.config,
        with_native=not args.no_deepeval,
        native_keys=native_keys,
        output_name=args.output_name,
        limit=args.limit,
        case_ids=args.ids.split(",") if args.ids else None,
    )
    s = doc["summary"]
    print(f"eval finished: {args.config} -> {_run_path(args.output_name or args.config)}")
    print(f"  completed {s['completed']}/{s['total']}, errors {s['errors']}")
    print("  custom:", {k: v.get("mean") for k, v in s["custom"].items()})
    print("  native:", {k: v.get("mean") for k, v in s["native"].items()})
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    from .evaluation import run_evaluation

    ids = args.ids.split(",") if args.ids else ["RAG-002", "RAG-049"]
    for name in ("baseline", "candidate"):
        doc = run_evaluation(name, with_native=not args.no_deepeval, case_ids=ids, output_name=f"smoke_{name}")
        s = doc["summary"]
        print(f"smoke {name}: completed {s['completed']}/{s['total']} errors {s['errors']} custom_mean={s['custom'].get('refusal_correctness',{}).get('mean')} native_faithfulness={s['native'].get('faithfulness',{}).get('mean')}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base, cand = _load_run(args.baseline), _load_run(args.candidate)
    comp = compare_runs(base, cand)
    out = ROOT / "reports" / "comparison.json"
    out.write_text(json.dumps(comp, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'metric':28s} {'baseline':>10s} {'candidate':>10s} {'delta':>10s}")
    for m in comp["metrics"]:
        fmt = lambda x: "N/A" if x is None else f"{x:.4f}"
        d = "N/A" if m["delta"] is None else f"{m['delta']:+.4f}"
        print(f"{m['key']:28s} {fmt(m['baseline']):>10s} {fmt(m['candidate']):>10s} {d:>10s}")
    print(f"saved: {out}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    base, cand = _load_run(args.baseline), _load_run(args.candidate)
    gate = evaluate_gate(base, cand, load_json(ROOT / "configs" / "gate.json"))
    out = ROOT / "reports" / "gate_result.json"
    out.write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"gate_passed={gate['gate_passed']} ({gate['checks_passed']}/{gate['checks_total']})")
    for chk in gate["checks"]:
        print(f"  [{'PASS' if chk['passed'] else 'FAIL'}] {chk['type']} {chk['key']}: threshold={chk['threshold']:+.3f} base={chk['baseline']} candidate={chk['candidate']} ({chk['reason']})")
    print(f"saved: {out}")
    return 0 if gate["gate_passed"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    base, cand = _load_run(args.baseline), _load_run(args.candidate)
    paths = write_reports(base, cand)
    gate = json.loads(paths["gate"].read_text(encoding="utf-8"))
    print(f"report written: {paths['html']} | {paths['markdown']} | gate_passed={gate['gate_passed']}")
    return 0


def cmd_repair_native(args: argparse.Namespace) -> int:
    from .evaluation import retry_failed_native_metrics

    result = retry_failed_native_metrics(_run_path(args.run))
    print(f"judge repair on {args.run}: {len(result['repaired'])} metric result(s) revisited")
    for x in result["repaired"]:
        print(f"  {x['case_id']} {x['metric']}: score={x['score']} error={x['error']}")
    return 0 if all(x["score"] is not None for x in result["repaired"]) else 1


def cmd_recompute_custom(args: argparse.Namespace) -> int:
    from .evaluation import recompute_custom_metrics_from_saved

    result = recompute_custom_metrics_from_saved(_run_path(args.run), note=args.note)
    print(f"recomputed rule metrics on {args.run} from saved real outputs; changed ground-truth cases={result['changed_cases']}")
    s = result["summary"]
    print("  fact coverage mean:", s["custom"]["expected_fact_coverage"]["mean"], "refusal correctness mean:", s["custom"]["refusal_correctness"]["mean"])
    return 0


def cmd_e2e(args: argparse.Namespace) -> int:
    from .multihop_e2e import create_e2e_job, render_markdown, select_cases
    from .studio_store import StudioStore
    from .studio_worker import JobWorker

    scope = args.scope
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    cases = select_cases(scope=scope, ids=ids)
    if args.output:
        output = Path(args.output)
    elif scope == "e2e_160":
        output = ROOT / "reports" / "v2" / "multihop_e2e_v1.json"
    else:
        output = ROOT / ".cache" / f"multihop_e2e_{scope}.json"
    if not output.is_absolute():
        output = ROOT / output
    db_path = Path(args.db) if args.db else ROOT / "runtime" / "studio.sqlite"
    store = StudioStore(db_path)
    job = create_e2e_job(
        store,
        scope=scope,
        ids=ids,
        max_network_calls=args.max_calls,
        max_total_tokens=args.max_tokens,
        idempotency_key=args.idempotency_key,
        output_path=str(output),
        max_retries=args.max_retries,
        min_call_interval_seconds=args.min_interval_seconds,
        variant=args.variant,
    )
    print(f"e2e job queued: {job['id']} scope={scope} cases={len(cases)} caps={args.max_calls} calls / {args.max_tokens} tokens", flush=True)
    print(f"report target: {output}", flush=True)
    worker = JobWorker(store, lease_seconds=args.lease_seconds)
    terminal = {"succeeded", "failed", "cancelled", "budget_exhausted"}
    job = store.get_job(job["id"])
    while job["status"] not in terminal:
        worker.run_once()
        job = store.get_job(job["id"])
        if job["status"] == "running":
            print(f"  progress {job['progress_completed']}/{job['progress_total']} usage={store.usage(job['id'])['attempts']} attempts", flush=True)
            if args.verbose_events:
                for event in store.list_events(job["id"], limit=4)[-4:]:
                    if event["event_type"] in {"llm_retry", "case_generation_done", "case_judged"}:
                        print(f"    {event['event_type']}: {event['message']}", flush=True)
        time.sleep(0.05)
    usage = store.usage(job["id"])
    print(f"e2e finished: {job['status']} id={job['id']} error={job['error']}", flush=True)
    print(f"usage: attempts={usage['attempts']} settled={usage['settled_attempts']} failed_unknown={usage['failed_unknown_attempts']} tokens={usage['total_tokens']} (prompt={usage['prompt_tokens']} completion={usage['completion_tokens']}) committed_tokens={usage['committed_tokens']}", flush=True)
    if job["status"] == "succeeded" and output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        md_path = output.with_suffix(".md")
        md_path.write_text(render_markdown(report), encoding="utf-8")
        s = report["summary"]
        print("summary:", json.dumps({
            "valid_outputs": s["generation"]["valid_outputs"],
            "errors": s["generation"]["errors"],
            "null_abstain_recall": s["abstention"]["null_abstain_recall"],
            "closed_form": s["answer_correctness"]["closed_form_deterministic"],
            "open_ended": s["answer_correctness"]["open_ended_same_model_llm_judge"],
            "groundedness": s["groundedness_llm_judged"],
        }, ensure_ascii=False), flush=True)
        print(f"saved: {output} | {md_path}", flush=True)
        return 0
    return 1


def cmd_calibration_export(args: argparse.Namespace) -> int:
    from .human_calibration import export_blinded_sheets

    source = Path(args.source)
    if not source.is_absolute():
        source = ROOT / source
    report = json.loads(source.read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    manifest = export_blinded_sheets(report, out, size=args.size, seed=args.seed)
    print(f"human calibration sheets exported: n={manifest['selected_n']} from eligible={manifest['eligible_saved_valid_answered_answerable']}")
    print(f"eligible by type: {manifest['eligible_by_type']}")
    print(f"sheets: {manifest['files']}")
    print(f"offline click-through pages (recommended): {manifest.get('html_files')}")
    print(f"manifest: {out / 'manifest.json'} ; instructions: {out / 'README.txt'}")
    print("AI judge labels were NOT copied into the blinded sheets. Two independent humans must fill their own copies.")
    return 0


def cmd_calibration_score(args: argparse.Namespace) -> int:
    from .human_calibration import score_ratings

    expected = None
    if args.manifest:
        mp = Path(args.manifest)
        if not mp.is_absolute():
            mp = ROOT / mp
        expected = json.loads(mp.read_text(encoding="utf-8")).get("selected_ids")
    result = score_ratings(args.a, args.b, expected_ids=expected)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"saved: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rqs", description="RAG Quality Studio: DeepEval-based Chinese RAG evaluation & regression toolkit")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config", help="validate local config, datasets and no-network readiness").set_defaults(func=cmd_check_config)
    ev = sub.add_parser("eval", help="run one version on evaluation set")
    ev.add_argument("--config", default="baseline", help="baseline/candidate or config path")
    ev.add_argument("--no-deepeval", action="store_true", help="skip native LLM-judge metrics; custom deterministic metrics still run")
    ev.add_argument("--native-metrics", default="", help="comma list: faithfulness,answer_relevancy,contextual_precision,contextual_recall")
    ev.add_argument("--limit", type=int, default=None, help="only first N cases (for debugging)")
    ev.add_argument("--ids", default="", help="comma-separated case ids")
    ev.add_argument("--output-name", default=None, help="report key under reports/runs")
    ev.set_defaults(func=cmd_eval)
    sm = sub.add_parser("smoke", help="tiny real API smoke for both versions")
    sm.add_argument("--ids", default="")
    sm.add_argument("--no-deepeval", action="store_true")
    sm.set_defaults(func=cmd_smoke)
    cp = sub.add_parser("compare", help="compare two saved runs")
    cp.add_argument("--baseline", default="baseline")
    cp.add_argument("--candidate", default="candidate")
    cp.set_defaults(func=cmd_compare)
    gt = sub.add_parser("gate", help="evaluate quality gate; exit 1 when it fails")
    gt.add_argument("--baseline", default="baseline")
    gt.add_argument("--candidate", default="candidate")
    gt.set_defaults(func=cmd_gate)
    rp = sub.add_parser("report", help="render JSON/Markdown/self-contained HTML reports from saved runs")
    rp.add_argument("--baseline", default="baseline")
    rp.add_argument("--candidate", default="candidate")
    rp.set_defaults(func=cmd_report)
    rn = sub.add_parser("repair-native", help="retry only failed DeepEval judge metrics using the JSON-repair adapter")
    rn.add_argument("--run", required=True, help="saved run key, e.g. baseline or candidate")
    rn.set_defaults(func=cmd_repair_native)
    rc = sub.add_parser("recompute-custom", help="after annotation review, re-score saved real outputs with current deterministic rules; no LLM calls")
    rc.add_argument("--run", required=True, help="saved run key, e.g. baseline or candidate")
    rc.add_argument("--note", default="annotation review; recompute rule metrics only")
    rc.set_defaults(func=cmd_recompute_custom)
    e2e = sub.add_parser("e2e", help="run/resume real MultiHop-RAG end-to-end evaluation with persistent budget ledger")
    e2e.add_argument("--scope", default="smoke_4", choices=["smoke_4", "dev_8", "e2e_160", "ids"])
    e2e.add_argument("--variant", default="v1.1", choices=["v1", "v1.1"], help="v1.1 is the approved output-budget-only revision; v1 reproduces original budgets")
    e2e.add_argument("--ids", default="", help="comma-separated MH-Qxxxx ids when --scope ids")
    e2e.add_argument("--max-calls", type=int, default=24, help="hard cap on real network attempts")
    e2e.add_argument("--max-tokens", type=int, default=120000, help="hard token budget; failed attempts keep conservative reservation")
    e2e.add_argument("--max-retries", type=int, default=2, help="retryable retries per real call (0-3)")
    e2e.add_argument("--min-interval-seconds", type=float, default=0.5, help="minimum seconds between real call starts (0-5)")
    e2e.add_argument("--output", default=None, help="full report JSON path; markdown is written next to it on success")
    e2e.add_argument("--idempotency-key", default=None)
    e2e.add_argument("--db", default=None, help="SQLite ledger database path (default runtime/studio.sqlite)")
    e2e.add_argument("--lease-seconds", type=float, default=120.0)
    e2e.add_argument("--verbose-events", action="store_true")
    e2e.set_defaults(func=cmd_e2e)
    ce = sub.add_parser("calibration-export", help="export two independent blinded human rating sheets; no AI labels included")
    ce.add_argument("--source", default="reports/v2/multihop_e2e_v1_1.json")
    ce.add_argument("--out-dir", default="runtime/human_calibration")
    ce.add_argument("--size", type=int, default=30)
    ce.add_argument("--seed", default="rqs-human-v1")
    ce.set_defaults(func=cmd_calibration_export)
    cs = sub.add_parser("calibration-score", help="compute Cohen kappa from two independently completed human rating CSVs")
    cs.add_argument("--a", required=True)
    cs.add_argument("--b", required=True)
    cs.add_argument("--manifest", default=None)
    cs.add_argument("--out", default=None)
    cs.set_defaults(func=cmd_calibration_score)
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_console()
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
