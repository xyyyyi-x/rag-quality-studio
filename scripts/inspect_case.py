r"""Inspect saved baseline/candidate evidence for one or more evaluation cases.

Usage (from project root):
    .\.venv\Scripts\python.exe scripts\inspect_case.py RAG-010 RAG-049

This is a read-only learning/diagnostic helper. It does not call any model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect saved real evaluation evidence per case")
    parser.add_argument("case_ids", nargs="*", default=["RAG-010", "RAG-049"], help="e.g. RAG-010 RAG-049")
    parser.add_argument("--runs", nargs="+", default=["baseline", "candidate"], help="run names under reports/runs")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    for name in args.runs:
        path = ROOT / "reports" / "runs" / f"{name}.json"
        if not path.exists():
            print(f"[skip] {name}: not found {path}")
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n===== {name} =====")
        by_id = {row["id"]: row for row in doc["results"]}
        for cid in args.case_ids:
            r = by_id.get(cid)
            if r is None:
                print(f"[skip] {cid}: not in this run")
                continue
            g = r.get("generation") or {}
            print(f"\n{cid} {r['question']}")
            print(f"  answerable={r['answerable']} category={r.get('category')} expected_chunks={r.get('expected_chunks')}")
            print("  retrieved:", [(h["chunk_id"], h["section"], round(h["score"], 2)) for h in g.get("retrieved", [])])
            print("  answer:", g.get("answer", "（无）"))
            print("  refused:", g.get("refused"), "citations:", g.get("citations"))
            print("  custom:", {k: round(v.get("score"), 4) for k, v in r.get("metrics", {}).get("custom", {}).items()})
            native = r.get("metrics", {}).get("native", {})
            print("  native:", {k: v.get("score") for k, v in native.items()} if native else "{} (skipped for unanswerable or --no-deepeval run)")
            if g.get("retrieved"):
                print("  retrieved_text_preview:")
                for h in g["retrieved"]:
                    preview = " ".join(h["text"].split())[:120]
                    print(f"    {h['chunk_id']} [{h['section']}] {preview}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
