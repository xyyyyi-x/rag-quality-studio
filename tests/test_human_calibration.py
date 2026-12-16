from __future__ import annotations

import csv
import json

import pytest

from rag_quality_studio.human_calibration import cohen_kappa, export_blinded_sheets, review_rows, score_ratings, select_blinded_sample


def fake_report():
    rows = []
    for i in range(10):
        rows.append({
            "id": f"X{i:02d}", "question_type": ["inference_query", "comparison_query", "temporal_query"][i % 3],
            "query": f"Question {i}", "gold_answer": "Alice", "answerable": True, "parse_error": None, "error": None,
            "effective_refused": False, "generation": {"answer": "Alice", "claims": [{"text": "claim", "passage_ids": ["P1"]}]},
            "passages": [{"passage_id": "P1", "title": "doc", "published_at": "2023", "source": "src", "text": "Alice was there."}],
            "_judge": {"answer_correct": True, "rationale": "SECRET_AI_JUDGE_REASON"},
        })
    # Not eligible: null, refused, schema-invalid.
    rows.append({"id": "N", "answerable": False, "generation": {"answer": "x"}, "parse_error": None, "error": None})
    rows.append({**rows[0], "id": "R", "effective_refused": True})
    rows.append({**rows[0], "id": "P", "parse_error": "bad JSON"})
    return {"results": rows}


def test_blinded_export_excludes_ai_judge_and_is_deterministic(tmp_path):
    report = fake_report()
    eligible = review_rows(report)
    assert len(eligible) == 10 and all(r["id"] not in {"N", "R", "P"} for r in eligible)
    assert [r["id"] for r in select_blinded_sample(eligible, 4)] == [r["id"] for r in select_blinded_sample(eligible, 4)]
    manifest = export_blinded_sheets(report, tmp_path / "sheets", size=6)
    assert manifest["selected_n"] == 6 and len(set(manifest["selected_ids"])) == 6
    assert len(manifest["html_files"]) == 2
    for rater in ("A", "B"):
        page = (tmp_path / "sheets" / f"rate_{rater}.html").read_text(encoding="utf-8")
        assert "SECRET_AI_JUDGE_REASON" not in page
        assert '"rater":"' not in page  # rater is embedded as a JS string literal, not a leaked object
        assert f'window.__RQS_RATER__ = "{rater}"' in page
        assert 'window.__RQS_DATA__ = {"protocol":"human-calibration-v1"' in page
        assert page.count('"item_id":') == 6
        assert "fetch(" not in page and "XMLHttpRequest" not in page and "http://" not in page and "https://" not in page
        assert "导出我的评分表 CSV" in page and "已自动保存" in page
    for name in ("rater_A.csv", "rater_B.csv"):
        text = (tmp_path / "sheets" / name).read_text(encoding="utf-8-sig")
        assert "SECRET_AI_JUDGE_REASON" not in text and "rating_answer_correct" in text
        with (tmp_path / "sheets" / name).open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 6
        assert all(r["rating_answer_correct"] == "" and r["rating_claims_grounded"] == "" for r in rows)
    saved = json.loads((tmp_path / "sheets" / "manifest.json").read_text(encoding="utf-8"))
    assert saved["selected_ids"] == manifest["selected_ids"]


def test_human_kappa_known_values_and_scoring(tmp_path):
    assert cohen_kappa([True, True, False, False], [True, False, False, False])["kappa"] == 0.5
    assert cohen_kappa([True, False], [True, False])["kappa"] == 1.0
    assert cohen_kappa([None, None], [True, False])["n"] == 0
    ids = ["a", "b", "c", "d"]
    path_a, path_b = tmp_path / "a.csv", tmp_path / "b.csv"
    fields = ["item_id", "rating_answer_correct", "rating_claims_grounded"]
    a_labels = [("correct", "all_supported"), ("correct", "all_supported"), ("incorrect", "some_unsupported"), ("uncertain", "all_supported")]
    b_labels = [("correct", "all_supported"), ("incorrect", "some_unsupported"), ("incorrect", "some_unsupported"), ("uncertain", "some_unsupported")]
    for path, labels in ((path_a, a_labels), (path_b, b_labels)):
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh); w.writerow(fields)
            for cid, (ans, gr) in zip(ids, labels):
                w.writerow([cid, ans, gr])
    result = score_ratings(path_a, path_b, expected_ids=ids)
    # answer: one uncertain excluded -> 3 pairs, 2 agree; grounded: all 4 pairs, 2 agree.
    assert result["rating_answer_correct"]["n"] == 3
    assert result["rating_answer_correct"]["observed_agreement"] == pytest.approx(2 / 3, abs=1e-6)
    assert result["rating_answer_correct"]["excluded_or_uncertain_ids"] == ["d"]
    assert result["rating_claims_grounded"]["n"] == 4 and result["rating_claims_grounded"]["observed_agreement"] == 0.5
    with pytest.raises(ValueError):
        score_ratings(path_a, path_b, expected_ids=["a", "b"])
