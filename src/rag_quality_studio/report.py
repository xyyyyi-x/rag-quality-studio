from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ROOT
from .gate import CUSTOM_REPORT_KEYS, METRIC_LABELS, NATIVE_REPORT_KEYS, compare_runs, evaluate_gate, metric_mean


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _delta_class(delta: float | None) -> str:
    if delta is None or abs(delta) < 0.0005:
        return "neutral"
    return "positive" if delta > 0 else "negative"


def case_issues(result: dict[str, Any]) -> list[str]:
    """Return human-readable failed/invalid metrics for one evaluated case."""
    issues: list[str] = []
    if result.get("error"):
        return [f"调用错误：{result['error']}"]
    metrics = result.get("metrics", {})
    for key, m in metrics.get("custom", {}).items():
        if float(m.get("score", 0.0)) < float(m.get("threshold", 1.0)):
            issues.append(f"{METRIC_LABELS.get(key, key)}={m.get('score')}：{m.get('reason','')}")
    for key, m in metrics.get("native", {}).items():
        if m.get("error"):
            issues.append(f"{METRIC_LABELS.get(key, key)}裁判异常：{m['error']}")
        elif m.get("score") is not None and float(m["score"]) < float(m.get("threshold", 0.0)):
            issues.append(f"{METRIC_LABELS.get(key, key)}={m['score']:.2f} < {m['threshold']:.2f}")
    return issues


def _gate_icon(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def build_summary_markdown(baseline: dict[str, Any], candidate: dict[str, Any], comparison: dict[str, Any], gate: dict[str, Any]) -> str:
    bm, cm = baseline["run_metadata"], candidate["run_metadata"]
    bs, cs = baseline["summary"], candidate["summary"]
    lines: list[str] = []
    a = lines.append
    a("# RAG Quality Studio 评测对比报告\n")
    a(f"> 自动生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（本机时间）  ")
    a(f"> 数据：`{cm.get('dataset_version')}`，{cm.get('dataset_cases')}条问题，{cm.get('knowledge_docs')}篇虚构制度，{cm.get('knowledge_chunks')}个章节块  ")
    a(f"> 被测与生成模型：`{cm.get('model')}`；DeepEval裁判模型：`{cm.get('judge_model')}`；DeepEval版本：`{cm.get('deepeval_version')}`  ")
    a(f"> 说明：知识库和评测集均为合成数据；LLM裁判与生成具有非确定性，本报告是特定快照，不是生产总体结论。\n")
    gate_text = "**PASS（通过）**" if gate["gate_passed"] else "**FAIL（未通过）**"
    a("## 一、结论摘要\n")
    a(f"- 质量门禁：{gate_text}，通过 {gate['checks_passed']}/{gate['checks_total']} 项。")
    a(f"- 基线 `{bm.get('version_name')}`：完成 {bs['completed']}/{bs['total']}，错误 {bs['errors']}；候选 `{cm.get('version_name')}`：完成 {cs['completed']}/{cs['total']}，错误 {cs['errors']}。")
    improved = [m for m in comparison["metrics"] if m["delta"] is not None and m["delta"] > 0.0005]
    declined = [m for m in comparison["metrics"] if m["delta"] is not None and m["delta"] < -0.0005]
    if improved:
        a("- 候选提升的指标：" + "；".join(f"{m['label']} {_fmt(m['delta'], True)}" for m in improved) + "。")
    if declined:
        a("- 候选回退的指标：" + "；".join(f"{m['label']} {_fmt(m['delta'], True)}" for m in declined) + "。")
    if not improved and not declined:
        a("- 两版已测指标均值一致，未观察到显著差异。")
    a("")
    a("## 二、总体指标对比\n")
    a("| 类别 | 指标 | V1 baseline | V2 candidate | 变化(V2−V1) |")
    a("|---|---|---:|---:|---:|")
    for m in comparison["metrics"]:
        cat = "自研确定性/规则" if m["category"] == "custom" else "DeepEval原生（LLM裁判）"
        a(f"| {cat} | {m['label']} | {_fmt(m['baseline'])} | {_fmt(m['candidate'])} | {_fmt(m['delta'], True)} |")
    a("\n> Evidence MRR由各可回答题的预期证据章节首次命中排名倒数取均值；不把LLM裁判与确定性指标混成一个总分。\n")
    a("## 三、质量门禁明细\n")
    a("| 检查 | 类型 | 指标 | 阈值 | V1 | V2 | 结果 |")
    a("|---|---|---|---:|---:|---:|---|")
    for chk in gate["checks"]:
        typ = "候选绝对下限" if chk["type"] == "absolute_min" else "允许相对回退"
        thr = f"≥{chk['threshold']:.2f}" if chk["type"] == "absolute_min" else f"变化≥{chk['threshold']:+.3f}"
        a(f"| {chk['type']}#{chk['key']} | {typ} | {chk['label']} | {thr} | {_fmt(chk['baseline'])} | {_fmt(chk['candidate'])} | {_gate_icon(chk['passed'])}：{chk['reason']} |")
    a("\n## 四、运行成本与延迟\n")
    a("| 项目 | V1 baseline | V2 candidate |")
    a("|---|---:|---:|")
    a(f"| 提示Token合计（含缓存命中的历史请求大小） | {bs['tokens']['prompt']} | {cs['tokens']['prompt']} |")
    a(f"| 补全Token合计 | {bs['tokens']['completion']} | {cs['tokens']['completion']} |")
    a(f"| 新网络生成调用数 | {bm.get('generation_client_stats', {}).get('network_calls', 'N/A')} | {cm.get('generation_client_stats', {}).get('network_calls', 'N/A')} |")
    a(f"| 生成缓存命中数 | {bm.get('generation_client_stats', {}).get('cache_hits', 'N/A')} | {cm.get('generation_client_stats', {}).get('cache_hits', 'N/A')} |")
    a(f"| 新生成墙钟延迟P50 / P95 (ms) | {bs['latency_ms_fresh_only']['p50_wall']} / {bs['latency_ms_fresh_only']['p95_wall']} | {cs['latency_ms_fresh_only']['p50_wall']} / {cs['latency_ms_fresh_only']['p95_wall']} |")
    a(f"| DeepEval裁判新网络调用数 | {bm.get('judge_client_stats', {}).get('network_calls', 0)} | {cm.get('judge_client_stats', {}).get('network_calls', 0)} |")
    a("")
    if not cm.get("pricing_configured"):
        a("> 未配置人民币/美元单价，报告只统计真实Token；`estimated_cost`为0不代表免费，请按DeepSeek账单/单价自行核算。\n")
    bmap = {r["id"]: r for r in baseline["results"]}
    cmap = {r["id"]: r for r in candidate["results"]}
    fixed = [cid for cid in cmap if cid in bmap and case_issues(bmap[cid]) and not case_issues(cmap[cid])]
    regressed = [cid for cid in cmap if cid in bmap and not case_issues(bmap[cid]) and case_issues(cmap[cid])]
    a("## 五、逐条差异与Bad Case\n")
    a(f"- V1有问题而V2修复的用例（{len(fixed)}）：{', '.join(fixed) if fixed else '无'}")
    a(f"- V1正常而V2回退的用例（{len(regressed)}）：{', '.join(regressed) if regressed else '无'}")
    bad_candidate = [cmap[cid] for cid in cmap if case_issues(cmap[cid])]
    a(f"- V2仍有至少一项指标未达阈值的用例（{len(bad_candidate)}）：{', '.join(r['id'] for r in bad_candidate) if bad_candidate else '无'}\n")
    for r in bad_candidate[:12]:
        a(f"### {r['id']} {r['question']}\n")
        g = r.get("generation") or {}
        a(f"- 类型：{r.get('category')}；V2回答：{(g.get('answer') or '（无）').replace(chr(10),' ')}")
        a(f"- V2引用：{g.get('citations', [])}；拒答={g.get('refused')}")
        a(f"- V2问题：{'；'.join(case_issues(r))}")
        if r["id"] in bmap:
            bg = bmap[r["id"]].get("generation") or {}
            a(f"- 对照V1回答：{(bg.get('answer') or '（无）').replace(chr(10),' ')}")
        a("")
    a("## 六、复现\n")
    a("```powershell\n.\\..\\..\\.venv\\Scripts\\python.exe -m rag_quality_studio.cli report\n```")
    a("\n报告由缓存结果重新渲染时不会再次调用模型；`reports/runs/baseline.json`与`candidate.json`保存全部逐条证据。\n")
    return "\n".join(lines) + "\n"


def _metric_bar_rows(comparison: dict[str, Any]) -> str:
    rows: list[str] = []
    for m in comparison["metrics"]:
        b = m["baseline"]
        c = m["candidate"]
        if b is None and c is None:
            continue
        bw = max(0.0, min(100.0, (b or 0) * 100))
        cw = max(0.0, min(100.0, (c or 0) * 100))
        dclass = _delta_class(m["delta"])
        rows.append(
            f'<div class="metric-row"><div class="metric-name">{html.escape(m["label"])}'
            f'<span class="pill {"custom" if m["category"]=="custom" else "native"}">{"规则" if m["category"]=="custom" else "LLM裁判"}</span></div>'
            f'<div class="bars"><div class="bar-line"><span class="val">{_fmt(b)}</span><div class="track"><div class="fill base" style="width:{bw:.1f}%"></div></div></div>'
            f'<div class="bar-line"><span class="val">{_fmt(c)}</span><div class="track"><div class="fill {"cand-good" if dclass=="positive" else "cand-bad" if dclass=="negative" else "cand"} " style="width:{cw:.1f}%"></div></div></div></div>'
            f'<div class="delta {dclass}">{_fmt(m["delta"], True)}</div></div>'
        )
    return "\n".join(rows)


def build_report_html(baseline: dict[str, Any], candidate: dict[str, Any], comparison: dict[str, Any], gate: dict[str, Any]) -> str:
    bm, cm = baseline["run_metadata"], candidate["run_metadata"]
    bs, cs = baseline["summary"], candidate["summary"]
    passed = gate["gate_passed"]
    badge = '<span class="badge pass">GATE PASS</span>' if passed else '<span class="badge fail">GATE FAIL</span>'
    rows_html: list[str] = []
    for m in comparison["metrics"]:
        dclass = _delta_class(m["delta"])
        cat = "自研规则" if m["category"] == "custom" else "DeepEval原生"
        rows_html.append(
            f'<tr><td><span class="pill {"custom" if m["category"]=="custom" else "native"}">{cat}</span></td><td>{html.escape(m["label"])}</td>'
            f'<td>{_fmt(m["baseline"])}</td><td>{_fmt(m["candidate"])}</td><td class="{dclass}">{_fmt(m["delta"], True)}</td></tr>'
        )
    gate_rows: list[str] = []
    for chk in gate["checks"]:
        cls = "pass" if chk["passed"] else "fail"
        typ = "绝对下限" if chk["type"] == "absolute_min" else "相对回退容忍"
        gate_rows.append(
            f'<tr><td>{html.escape(chk["label"])}</td><td>{typ}</td><td>{chk["threshold"]:+.2f}</td><td>{_fmt(chk["baseline"])}</td><td>{_fmt(chk["candidate"])}</td>'
            f'<td><span class="badge {cls}">{_gate_icon(chk["passed"])}</span></td><td>{html.escape(chk["reason"])}</td></tr>'
        )
    bmap = {r["id"]: r for r in baseline["results"]}
    cmap = {r["id"]: r for r in candidate["results"]}
    fixed = [cid for cid in cmap if cid in bmap and case_issues(bmap[cid]) and not case_issues(cmap[cid])]
    regressed = [cid for cid in cmap if cid in bmap and not case_issues(bmap[cid]) and case_issues(cmap[cid])]
    bad = [cmap[cid] for cid in cmap if case_issues(cmap[cid])]

    def case_card(r: dict[str, Any], baseline_case: dict[str, Any] | None = None) -> str:
        g = r.get("generation") or {}
        issues = "".join(f"<li>{html.escape(x)}</li>" for x in case_issues(r))
        ans = html.escape(g.get("answer") or "（无回答）")
        expected = html.escape(r.get("reference_answer") or "")
        cites = ", ".join(g.get("citations", [])) or "（空）"
        retrieved = ", ".join(g.get("retrieved_chunk_ids", [])) or "（无）"
        bg = (baseline_case or {}).get("generation") or {}
        base_block = ""
        if baseline_case is not None:
            base_block = f'<div class="mini"><b>V1 baseline回答：</b>{html.escape(bg.get("answer") or "（无）")}<br><b>V1引用：</b>{html.escape(", ".join(bg.get("citations", [])) or "（空）")}</div>'
        return f'''<details class="case-card"><summary><span class="cid">{html.escape(r["id"])}</span> {html.escape(r["question"])} <span class="tag">{html.escape(str(r.get("category","")))}</span></summary>
<div class="case-body"><div><b>V2 candidate回答：</b>{ans}</div><div><b>标准答案：</b>{expected}</div><div><b>V2引用：</b>{html.escape(cites)}　<b>检索上下文：</b>{html.escape(retrieved)}</div><div class="issue"><b>未通过/异常项：</b><ul>{issues}</ul></div>{base_block}</div></details>'''

    bad_html = "\n".join(case_card(r, bmap.get(r["id"])) for r in bad) or '<div class="empty">候选版本没有低于阈值的用例。</div>'
    fixed_html = "\n".join(case_card(cmap[cid], bmap.get(cid)) for cid in fixed) or '<div class="empty">没有从失败转为通过的用例。</div>'
    reg_html = "\n".join(case_card(cmap[cid], bmap.get(cid)) for cid in regressed) or '<div class="empty">没有从通过变为失败的回归用例。</div>'
    kpis = [
        ("测试用例", f"{cs['completed']} / {cs['total']}"),
        ("可回答 / 不可回答", f"{cs['answerable_completed']} / {cs['unanswerable_completed']}"),
        ("DeepEval原生裁判", f"{sum(1 for k in NATIVE_REPORT_KEYS if cs['native'].get(k, {}).get('n'))} 项"),
        ("被测模型", str(cm.get("model"))),
        ("门禁", f"{gate['checks_passed']} / {gate['checks_total']} 通过"),
    ]
    kpi_html = "".join(f'<div class="kpi"><div class="kpi-v">{html.escape(v)}</div><div class="kpi-l">{html.escape(k)}</div></div>' for k, v in kpis)
    html_doc = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG Quality Studio · 评测报告</title>
<style>
:root{{--ink:#172033;--muted:#64708a;--line:#dfe5f2;--indigo:#4f46e5;--cyan:#0891b2;--green:#0f9d76;--red:#d64562}}
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5fb;color:var(--ink);font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}}main{{max-width:1240px;margin:0 auto;padding:32px 24px 64px}}
.hero{{background:linear-gradient(125deg,#171a38,#2d2b78 55%,#0b7285);color:#fff;border-radius:22px;padding:34px 38px;box-shadow:0 12px 30px #22245a22}}h1{{margin:0 0 6px;font-size:32px;letter-spacing:.4px}}.hero p{{margin:4px 0;color:#d7dcfa}}.badge{{display:inline-block;border-radius:999px;padding:5px 12px;font-size:12px;font-weight:700;letter-spacing:.4px}}.pass{{background:#d9f7ec;color:#087358}}.fail{{background:#ffe0e7;color:#a92243}}.hero .badge{{margin-top:14px;font-size:14px;padding:7px 16px}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0 22px}}.kpi{{background:#fff;border:1px solid var(--line);border-radius:14px;padding:15px 16px}}.kpi-v{{font-size:20px;font-weight:750;color:#2c2c78;word-break:break-word}}.kpi-l{{color:var(--muted);font-size:12px;margin-top:2px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:22px 24px;margin:16px 0;box-shadow:0 4px 13px #24305b0a}}h2{{font-size:20px;margin:0 0 14px}}h3{{font-size:15px;margin:20px 0 8px}}table{{width:100%;border-collapse:collapse}}th{{text-align:left;color:#53617b;font-size:12px;text-transform:uppercase;letter-spacing:.4px}}th,td{{padding:10px 9px;border-bottom:1px solid #edf0f7}}td.num{{font-variant-numeric:tabular-nums}}.positive{{color:var(--green);font-weight:700}}.negative{{color:var(--red);font-weight:700}}.neutral{{color:var(--muted)}}
.grid2{{display:grid;grid-template-columns:1.12fr .88fr;gap:16px}}.muted{{color:var(--muted)}}.pill{{display:inline-block;font-size:11px;border-radius:6px;padding:2px 7px;margin-right:7px}}.custom{{background:#e6f7f4;color:#087e70}}.native{{background:#ebe9ff;color:#4338ca}}
.metric-row{{display:grid;grid-template-columns:280px 1fr 78px;gap:14px;align-items:center;padding:8px 0;border-bottom:1px solid #f0f2f8}}.metric-name{{font-size:12.5px}}.bars{{display:grid;gap:6px}}.bar-line{{display:flex;align-items:center;gap:8px}}.val{{font:11px Consolas,monospace;width:51px;text-align:right;color:#43516c}}.track{{height:10px;flex:1;background:#eef1f8;border-radius:999px;overflow:hidden}}.fill{{height:100%;border-radius:999px}}.base{{background:#a6b4d1}}.cand{{background:#6d67e8}}.cand-good{{background:#14a985}}.cand-bad{{background:#e25c7a}}.delta{{font:700 12px Consolas,monospace;text-align:right}}
.legend{{font-size:12px;color:var(--muted);margin-bottom:8px}}.legend i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 5px 0 12px}}.case-card{{border:1px solid var(--line);border-radius:11px;margin:10px 0;background:#fbfcff;overflow:hidden}}.case-card summary{{cursor:pointer;padding:12px 15px;font-weight:600}}.case-card[open] summary{{background:#f0f2fc;border-bottom:1px solid var(--line)}}.cid{{color:var(--indigo);font-family:Consolas,monospace;margin-right:6px}}.tag{{font-weight:400;font-size:11px;background:#e9edf8;color:#52607c;padding:2px 7px;border-radius:6px;margin-left:6px}}.case-body{{padding:14px 17px;display:grid;gap:7px}}.case-body b{{color:#273455}}.mini{{background:#f2f5fa;border-radius:8px;padding:9px 11px;color:#4a5870}}.issue{{border-left:3px solid #e25c7a;background:#fff4f6;padding:7px 12px;border-radius:0 8px 8px 0}}.issue ul{{margin:3px 0 0;padding-left:19px}}.empty{{padding:14px;color:var(--muted);background:#f7f9fd;border-radius:9px}}ul{{margin:6px 0;padding-left:22px}}footer{{color:var(--muted);font-size:12px;text-align:center;margin-top:20px}}code{{background:#eef1f8;padding:1px 5px;border-radius:4px}}@media(max-width:940px){{.kpis{{grid-template-columns:repeat(2,1fr)}}.grid2{{grid-template-columns:1fr}}.metric-row{{grid-template-columns:1fr}}.hero{{padding:25px}}}}
</style></head><body><main>
<section class="hero"><h1>RAG Quality Studio</h1><p>基于 DeepEval 的企业知识库 RAG 中文质量评测与回归报告</p><p>数据集 <b>{html.escape(str(cm.get("dataset_version")))}</b> · {cm.get("dataset_cases")} 条问题 · {cm.get("knowledge_docs")} 篇虚构制度 · {cm.get("knowledge_chunks")} 个章节块</p><p>被测与生成模型 <b>{html.escape(str(cm.get("model")))}</b> · DeepEval裁判 <b>{html.escape(str(cm.get("judge_model")))}</b> · DeepEval <b>{html.escape(str(cm.get("deepeval_version")))}</b></p>{badge}</section>
<div class="kpis">{kpi_html}</div>
<div class="card"><h2>01 · V1 baseline vs V2 candidate</h2><p class="muted">V1：字符二元组BM25 + Top-1 + 基础提示词。V2：章节感知加权BM25 + 受控同义扩展 + 浅层重排 + 置信差距裁剪 + 严格依据/引用提示词。以下均为0–1指标。</p>
<table><thead><tr><th>类别</th><th>指标</th><th>V1 baseline</th><th>V2 candidate</th><th>变化 V2−V1</th></tr></thead><tbody>{''.join(rows_html)}</tbody></table>
<h3>可视化对比</h3><div class="legend">V1 baseline<i style="background:#a6b4d1"></i>V2 candidate<i style="background:#6d67e8"></i>（提升/回退用绿/红显示）</div>{_metric_bar_rows(comparison)}</div>
<div class="card"><h2>02 · 质量门禁</h2><table><thead><tr><th>指标</th><th>类型</th><th>阈值/容忍</th><th>V1</th><th>V2</th><th>结果</th><th>原因</th></tr></thead><tbody>{''.join(gate_rows)}</tbody></table><p class="muted">门禁同时使用绝对下限与相对基线最大回退；必需指标缺失直接判为失败。阈值配置：<code>configs/gate.json</code>。</p></div>
<div class="card"><h2>03 · 延迟与Token</h2><table><thead><tr><th>项目</th><th>V1 baseline</th><th>V2 candidate</th></tr></thead><tbody>
<tr><td>提示Token合计（包含缓存请求的输入规模）</td><td>{bs["tokens"]["prompt"]}</td><td>{cs["tokens"]["prompt"]}</td></tr><tr><td>补全Token合计</td><td>{bs["tokens"]["completion"]}</td><td>{cs["tokens"]["completion"]}</td></tr><tr><td>新生成网络调用 / 缓存命中</td><td>{bm.get("generation_client_stats",{}).get("network_calls","N/A")} / {bm.get("generation_client_stats",{}).get("cache_hits","N/A")}</td><td>{cm.get("generation_client_stats",{}).get("network_calls","N/A")} / {cm.get("generation_client_stats",{}).get("cache_hits","N/A")}</td></tr><tr><td>新生成墙钟延迟 P50 / P95 (ms)</td><td>{bs["latency_ms_fresh_only"]["p50_wall"]} / {bs["latency_ms_fresh_only"]["p95_wall"]}</td><td>{cs["latency_ms_fresh_only"]["p50_wall"]} / {cs["latency_ms_fresh_only"]["p95_wall"]}</td></tr><tr><td>DeepEval裁判新网络调用数</td><td>{bm.get("judge_client_stats",{}).get("network_calls",0)}</td><td>{cm.get("judge_client_stats",{}).get("network_calls",0)}</td></tr></tbody></table><p class="muted">未配置单价时只记录真实Token，不虚构金额。延迟只统计本次新生成请求，缓存命中单独标记。LLM裁判调用次数与成本独立于生成。</p></div>
<div class="card"><h2>04 · 修复、回退与残余问题</h2><p><span class="badge pass">修复 {len(fixed)}</span>　<span class="badge fail">回退 {len(regressed)}</span>　<span class="badge" style="background:#eef1f8;color:#445">V2仍存问题 {len(bad)}</span></p>
<h3>从V1失败到V2修复</h3>{fixed_html}<h3>从V1正常到V2回退</h3>{reg_html}<h3>V2仍有未达标项</h3>{bad_html}</div>
<footer>RAG Quality Studio v0.1 · 上游评测内核 DeepEval {html.escape(str(cm.get("deepeval_version")))} · 合成数据，仅用于作品集与工程评测演示 · 生成时间 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</footer>
</main></body></html>'''
    return html_doc


def write_reports(baseline: dict[str, Any], candidate: dict[str, Any], out_dir: Path | None = None) -> dict[str, Path]:
    out_dir = out_dir or ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison = compare_runs(baseline, candidate)
    gate = evaluate_gate(baseline, candidate)
    (out_dir / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "gate_result.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    md = build_summary_markdown(baseline, candidate, comparison, gate)
    (out_dir / "summary.md").write_text(md, encoding="utf-8", newline="\n")
    html_doc = build_report_html(baseline, candidate, comparison, gate)
    (out_dir / "report.html").write_text(html_doc, encoding="utf-8", newline="\n")
    return {"comparison": out_dir / "comparison.json", "gate": out_dir / "gate_result.json", "markdown": out_dir / "summary.md", "html": out_dir / "report.html"}
