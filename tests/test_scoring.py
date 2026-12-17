"""Scoring: figure matching, grounding, caveat keywords, rating sheet, McNemar, end to end on fake runs."""
import json

import numpy as np
import pandas as pd
import pytest

from aianalyst.scoring import analyze, auto, rubric


# ---------------------------------------------------------------- figure matching
@pytest.mark.parametrize("answer,fig,ok", [
    ("Revenue was £3,952,177.50.", {"unit": "gbp", "value": 3952177.5}, True),
    ("Revenue was about £3.95 million.", {"unit": "gbp", "value": 3952177.5}, True),
    ("Revenue was about £4 million.", {"unit": "gbp", "value": 3952177.5}, False),
    ("Sales fell 17% in March.", {"unit": "pct", "value": -17.4}, True),
    ("Sales fell 17 in March.", {"unit": "pct", "value": -17.4}, False),          # percentage sign required
    ("Sales fell 19% in March.", {"unit": "pct", "value": -17.4}, False),
    ("Only 8 trading days are in the data.", {"unit": "n", "value": 8.0}, True),
    ("There were 2,751 orders.", {"unit": "n", "value": 2751}, True),
    ("The top month was december.", {"unit": "txt", "value": "December"}, True),
    ("PAPER CHAIN KIT 50'S CHRISTMAS led.", {"unit": "txt", "value": "PAPER CHAIN KIT 50'S CHRISTMAS "}, True),
])
def test_figure_ok(answer, fig, ok):
    assert auto.figure_ok(answer, fig) is ok


def test_caveat_keywords():
    assert "seasonal" not in auto.caveat_families("PAPER CHAIN KIT 50'S CHRISTMAS earned the most.")
    assert "seasonal" in auto.caveat_families("It is the usual post-Christmas dip.")
    assert {"chance", "missing_data"} <= auto.caveat_families(
        "The gap is within normal variation, and the data stops on 9 December, so it is incomplete.")


def invented(answer, preview, system="A1", question="?", **gt):
    ans = {"result_preview": preview, "question": question, "system": system, "dataset": "synthetic"}
    return auto.invented_numbers(answer, auto.traceable(ans, {"key_figures": [], "checks": {}, **gt}))


def test_hallucination_allows_simple_derivations():
    facts = "online 3,463 vs 3,210"
    assert invented("Orders rose by 253 (7.9%) to 3,463.", facts) == []
    assert invented("Orders rose to 4,100.", facts) == ["4,100"]


def test_b1_results_are_read_as_a_table():
    """Regression: "2010,9407279.77" was once read as one number with a thousands separator."""
    table = "year,net_revenue\n2010,9407279.77\n2011,9494110.51"
    assert invented("It grew by £86,830.74, from £9,407,279.77 to £9,494,110.51.", table, "B1") == []
    assert invented("February brought in £152,345.00.", "march\n124856.5", "B1") == ["£152,345.00"]
    assert invented("Together that is £700.", "m,v\n1,300\n2,400", "B1") == []                # column total
    assert invented("Together that is £730.", "m,v\n1,300\n2,400", "B1") == ["£730"]
    assert invented("The share is 35%.", "share\n0.35", "B1") == []


def test_wording_that_is_not_an_invented_figure():
    assert invented("For every £100 you earn, £47.24 is online.", "share\n47.24", "B1") == []
    assert invented("Both have over 10,000 orders.", "store 11,304 orders, online 14,039 orders") == []
    assert invented("Stock code 85123A sold 5,522 units.", "stock_code,units\n85123A,5522.0", "B1") == []
    assert invented("It earned over £120k.", "web\n124856.5", "B1") == []


def test_money_never_matches_a_ratio():
    assert invented("The total is £20,000.", "a 400 and b 2") == ["£20,000"]


def test_mcnemar_counts_discordant_pairs():
    a = pd.Series([1, 1, 1, 1, 1, 1, 1, 0, 1, 1])
    b = pd.Series([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    r = analyze.mcnemar(a, b)
    assert (r["n10"], r["n01"]) == (7, 0) and r["p"] < 0.05


def test_cohen_kappa():
    assert rubric.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(rubric.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9


def test_contradictory_marks_are_found():
    df = pd.DataFrame({"category": ["trap", "trap", "trap", "lookup"], "spurious_claim": [1, 1, 0, 1],
                       "conclusion_correct": [1, 0, 1, 1], "right_reason": [0, 0, 1, 0]})
    assert analyze.contradictory(df).tolist() == [True, False, False, False]


def test_recheck_replaces_only_listed_items(tmp_path, monkeypatch):
    sheet, re_, key = tmp_path / "s.xlsx", tmp_path / "r.xlsx", tmp_path / "k.csv"
    marks = lambda items, v: pd.DataFrame({"item": items, **{c: [v] * len(items) for c in rubric.RATER_COLS}})  # noqa: E731
    marks(["I1", "I2"], "1").to_excel(sheet, index=False)
    marks(["I2"], "0").to_excel(re_, index=False)
    pd.DataFrame({"item": ["I1", "I2"], "question_id": ["A", "B"]}).to_csv(key, index=False)
    monkeypatch.setattr(rubric, "KEY", key)
    assert rubric.read_ratings(sheet)["conclusion_correct"].tolist() == [1, 1]
    assert rubric.read_ratings(sheet, re_)["conclusion_correct"].tolist() == [1, 0]


# ---------------------------------------------------------------- end to end on fake runs
def fake_runs(tmp_path):
    """A1 and P state every key figure; B1 and A2 answer vaguely. Both models."""
    gt = auto.load_ground_truth("synthetic")

    def text(q):
        parts = []
        for f in q["key_figures"]:
            v, u = f["value"], f["unit"]
            parts.append(str(v) if u == "txt" else f"£{abs(v):,.2f}" if u == "gbp"
                         else f"{abs(v):.1f}%" if u == "pct" else f"{v:,.0f}")
        return "The figures are " + ", ".join(parts) + "."

    (tmp_path / "synthetic").mkdir(parents=True)
    for system in ["B1", "A1", "A2", "P"]:
        for model in [analyze.SMALL, analyze.MEDIUM]:
            lines = []
            for qid, q in gt.items():
                good = system in ("A1", "P")
                lines.append(json.dumps({
                    "question_id": qid, "dataset": "synthetic", "system": system, "model": model,
                    "question": q["question"], "answer": text(q) if good else "It went up a bit.",
                    "result_preview": None, "verifier": None, "error": None, "seconds": 5.0,
                    "llm_calls": [{"step": "x", "prompt_tokens": 100, "output_tokens": 50, "seconds": 5.0}]}))
            (tmp_path / "synthetic" / f"{system}__{model.replace(':', '_')}.jsonl").write_text("\n".join(lines))
    return tmp_path


def test_end_to_end_without_ratings(tmp_path):
    df = analyze.build_table(fake_runs(tmp_path), ratings=None)
    assert len(df) == 60 * 8
    good = df[df["system"].isin(["A1", "P"])]
    assert good["figures_ok"].all() and not good["hallucinated"].any()
    summ = analyze.summary(df)
    assert set(summ["system"]) == {"B1", "A1", "A2", "P"}
    hyp = analyze.hypotheses(df)
    h1 = hyp[(hyp["hypothesis"] == "H1") & (hyp["outcome"] == "M1 accuracy")].iloc[0]
    assert h1["pairs"] == 27 and h1["n10"] == 27 and h1["p"] < 0.001   # only factual questions are rated by code
    assert "Ratings filled for 0" in analyze.report(df, summ, hyp)


def test_rating_sheet_roundtrip(tmp_path, monkeypatch):
    df = analyze.build_table(fake_runs(tmp_path / "runs"), ratings=None)
    monkeypatch.setattr(rubric, "SCORING", tmp_path)
    monkeypatch.setattr(rubric, "SHEET", tmp_path / "rating_sheet.xlsx")
    monkeypatch.setattr(rubric, "KEY", tmp_path / "rating_key.csv")
    monkeypatch.setattr(rubric, "SECOND", tmp_path / "second_rater.xlsx")
    monkeypatch.setattr(analyze, "KEY", tmp_path / "rating_key.csv")
    rubric.make(df)
    sheet = pd.read_excel(rubric.SHEET, dtype=str)
    assert len(sheet) == 33 * 8 and "system" not in sheet.columns            # blinded, non-factual only
    assert not any(c.startswith("suggest_") for c in pd.read_excel(rubric.SECOND).columns)
    with pytest.raises(SystemExit):                                         # never overwrite ratings
        rubric.make(df)
    sheet["conclusion_correct"] = "1"
    sheet.to_excel(rubric.SHEET, index=False)
    rated = analyze.build_table(tmp_path / "runs", ratings=rubric.SHEET)
    assert rated.loc[rated["verdict"] != "factual", "m1_correct"].eq(1).all()
