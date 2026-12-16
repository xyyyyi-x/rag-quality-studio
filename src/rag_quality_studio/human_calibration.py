"""Blinded human-calibration sheets and Cohen's kappa for saved v1 answers.

The tool never invents ratings: output CSV ratings are blank until independent
humans fill them. AI judge fields are deliberately excluded from the sheets.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

SHEET_FIELDS = [
    "item_id", "question_type", "question", "gold_answer", "candidate_answer",
    "candidate_claims", "candidate_evidence",
    "rating_answer_correct", "rating_claims_grounded", "rater_notes",
]
RATER_TEMPLATE = Path(__file__).resolve().parent / "static" / "rater.html"


def review_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for row in report.get("results") or []:
        if not row.get("answerable") or row.get("error") or row.get("parse_error") is not None:
            continue
        gen = row.get("generation") or {}
        if row.get("effective_refused") or not gen.get("answer"):
            continue
        out.append(row)
    return out


def select_blinded_sample(rows: Sequence[dict[str, Any]], size: int = 30, seed: str = "rqs-human-v1") -> list[dict[str, Any]]:
    if size < 1:
        raise ValueError("size must be positive")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("question_type") or "unknown"), []).append(row)
    for qtype, group in groups.items():
        group.sort(key=lambda r: hashlib.sha256(f"{seed}|{r['id']}".encode("utf-8")).hexdigest())
    selected: list[dict[str, Any]] = []
    cursor = {qtype: 0 for qtype in groups}
    types = sorted(groups, key=lambda t: (len(groups[t]), t))
    while len(selected) < min(size, len(rows)):
        advanced = False
        for qtype in types:
            idx = cursor[qtype]
            if idx < len(groups[qtype]):
                selected.append(groups[qtype][idx])
                cursor[qtype] += 1
                advanced = True
                if len(selected) >= min(size, len(rows)):
                    break
        if not advanced:
            break
    return sorted(selected, key=lambda r: r["id"])


def _sheet_record(row: dict[str, Any]) -> dict[str, str]:
    gen = row.get("generation") or {}
    claims = "\n".join(f"{i}. {c.get('text','')} [{', '.join(c.get('passage_ids') or []) or '未引用'}]" for i, c in enumerate(gen.get("claims") or [], 1))
    passages = "\n".join(
        f"[{p.get('passage_id')}] {p.get('title') or p.get('doc_id')} | {p.get('published_at') or ''} | {p.get('source') or ''}\n{p.get('text') or ''}"
        for p in row.get("passages") or []
    )
    return {
        "item_id": row["id"], "question_type": row.get("question_type", ""),
        "question": row.get("query", ""), "gold_answer": str(row.get("gold_answer") or ""),
        "candidate_answer": str(gen.get("answer") or ""), "candidate_claims": claims,
        "candidate_evidence": passages, "rating_answer_correct": "", "rating_claims_grounded": "", "rater_notes": "",
    }


def _annotation_item(row: dict[str, Any]) -> dict[str, Any]:
    """Minimal blind item for the offline one-at-a-time rater; never includes AI judge fields."""
    gen = row.get("generation") or {}
    return {
        "item_id": row["id"],
        "question_type": row.get("question_type", ""),
        "question": row.get("query", ""),
        "gold_answer": str(row.get("gold_answer") or ""),
        "candidate_answer": str(gen.get("answer") or ""),
        "claims": [{"text": str(c.get("text") or ""), "passage_ids": [str(x) for x in (c.get("passage_ids") or [])]} for c in gen.get("claims") or []],
        "passages": [
            {"passage_id": str(p.get("passage_id") or ""), "title": str(p.get("title") or ""), "published_at": str(p.get("published_at") or ""), "source": str(p.get("source") or ""), "text": str(p.get("text") or "")}
            for p in row.get("passages") or []
        ],
    }


def _safe_inline_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def export_annotation_html(report: dict[str, Any], out_dir: Path | str, *, size: int = 30, seed: str = "rqs-human-v1", raters: Sequence[str] = ("A", "B")) -> list[str]:
    """Write one self-contained offline click-through HTML per rater (no network, no AI labels)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    template = RATER_TEMPLATE.read_text(encoding="utf-8")
    rows = select_blinded_sample(review_rows(report), size=size, seed=seed)
    data = {"protocol": "human-calibration-v1", "seed": seed, "items": [_annotation_item(r) for r in rows]}
    paths: list[str] = []
    for rater in raters:
        if not str(rater).isalnum() or len(str(rater)) > 8:
            raise ValueError("rater id must be short alphanumeric")
        html = template.replace("__RATER__", _safe_inline_json(str(rater))).replace("__DATA__", _safe_inline_json(data))
        path = out / f"rate_{rater}.html"
        path.write_text(html, encoding="utf-8")
        paths.append(str(path))
    return paths


def export_blinded_sheets(report: dict[str, Any], out_dir: Path | str, *, size: int = 30, seed: str = "rqs-human-v1", raters: Sequence[str] = ("A", "B")) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eligible = review_rows(report)
    selected = select_blinded_sample(eligible, size=size, seed=seed)
    records = [_sheet_record(r) for r in selected]
    paths = []
    for rater in raters:
        path = out / f"rater_{rater}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SHEET_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        paths.append(str(path))
    html_paths = export_annotation_html(report, out, size=size, seed=seed, raters=raters)
    manifest = {
        "protocol": "human-calibration-v1", "seed": seed, "eligible_saved_valid_answered_answerable": len(eligible),
        "eligible_by_type": dict(sorted(Counter(str(r.get("question_type")) for r in eligible).items())),
        "selected_n": len(selected), "selected_ids": [r["id"] for r in selected], "files": paths, "html_files": html_paths,
        "instructions": {
            "independence": "两位评分者分别独立填写，不互相看答案，不看AI裁判输出；不要运行或查看v1报告中的AI裁判理由后再贴标签。",
            "rating_answer_correct": "correct / incorrect / uncertain：只按gold_answer判断候选最终答案是否语义等价。",
            "rating_claims_grounded": "all_supported / some_unsupported / uncertain：只按candidate_evidence判断candidate_claims是否全部有支持；有任意一条无支持或过度推断选some_unsupported。",
            "uncertain": "保留为uncertain/空白，计算时剔除并报告覆盖，不强迫猜。",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "README.txt").write_text(
        "这是两位独立人工评分者的盲评材料，AI不能替你填写。\n"
        "【推荐】你双击 rate_A.html，朋友双击 rate_B.html（用 Edge/Chrome 打开即可，完全离线，不发网络请求）。\n"
        "每次只显示一条：点选‘答案是否正确’和‘claims是否全部有支持’，填完自动保存在本机浏览器；可点下一条。\n"
        "两人各自独立填写，不互看，不看AI裁判结论。不确定可选不确定，不要硬猜。\n"
        "全部填完后点绿色‘导出我的评分表CSV’，把下载的 rater_A_ratings.csv / rater_B_ratings.csv 发回给项目负责人。\n"
        "备选：也可用Excel填 rater_A.csv / rater_B.csv 的后三列，保存CSV UTF-8；网页版不需要装软件。\n"
        "人工登记若有疑问保留给项目负责人；最终计算只读导出的CSV，不读取AI标签。\n",
        encoding="utf-8",
    )
    return manifest


_TRUE = {"correct", "all_supported", "supported", "true", "yes", "1", "对", "正确", "有支持"}
_FALSE = {"incorrect", "some_unsupported", "unsupported", "false", "no", "0", "错", "错误", "无支持"}
_SKIP = {"", "uncertain", "skip", "na", "n/a", "不确定"}


def _binary(value: str) -> bool | None:
    v = (value or "").strip().lower()
    if v in _SKIP:
        return None
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"无法识别的评分标签：{value!r}")


def cohen_kappa(a: Sequence[bool | None], b: Sequence[bool | None]) -> dict[str, Any]:
    pairs = [(bool(x), bool(y)) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "observed_agreement": None, "expected_agreement": None, "kappa": None, "table": {}}
    table = Counter((str(x).lower(), str(y).lower()) for x, y in pairs)
    po = sum(x == y for x, y in pairs) / n
    ax = sum(x for x, _ in pairs) / n
    by = sum(y for _, y in pairs) / n
    pe = ax * by + (1 - ax) * (1 - by)
    kappa = None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)
    return {
        "n": n, "observed_agreement": round(po, 6), "expected_agreement": round(pe, 6),
        "kappa": None if kappa is None else round(kappa, 6),
        "table": {f"A_{k[0]}_B_{k[1]}": v for k, v in sorted(table.items())},
    }


def _read_ratings(path: Path | str) -> dict[str, dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "item_id" not in rows[0]:
        raise ValueError(f"不是有效评分表：{path}")
    return {r["item_id"]: r for r in rows}


def score_ratings(path_a: Path | str, path_b: Path | str, *, expected_ids: Sequence[str] | None = None) -> dict[str, Any]:
    a, b = _read_ratings(path_a), _read_ratings(path_b)
    ids = sorted(set(a) | set(b))
    if expected_ids is not None:
        if set(ids) != set(expected_ids):
            raise ValueError("评分表条目与manifest不一致")
    out: dict[str, Any] = {"protocol": "human-calibration-v1", "files": [str(path_a), str(path_b)], "n_items_union": len(ids)}
    for field in ("rating_answer_correct", "rating_claims_grounded"):
        av, bv, both_blank = [], [], []
        for cid in ids:
            x = a.get(cid, {}).get(field, "") if cid in a else None
            y = b.get(cid, {}).get(field, "") if cid in b else None
            xb = _binary(x) if x is not None else None
            yb = _binary(y) if y is not None else None
            av.append(xb); bv.append(yb)
            if xb is None or yb is None:
                both_blank.append(cid)

        stats = cohen_kappa(av, bv)
        stats["excluded_or_uncertain_ids"] = both_blank
        stats["coverage_of_union"] = round(stats["n"] / len(ids), 6) if ids else None
        out[field] = stats
    return out
