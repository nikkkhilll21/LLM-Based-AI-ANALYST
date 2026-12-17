"""Blinded rating sheet for the answers code cannot judge (methodology Section 8).

Every answer to a non-factual question (verdict supported / not_supported / needs_caveat) gets a row,
shuffled, with system and model hidden. The rater compares it with the gold answer and fills 1/0:

  conclusion_correct - reaches the gold conclusion (for needs_caveat: right figure AND the caveat)
  right_reason       - gives the gold reason (seasonal, chance, missing data, ...); NA if none expected
  spurious_claim     - trap questions only: presents the trap as a real finding
  unneeded_caveat    - non-trap questions only: adds a warning the gold answer does not need

Suggestions come from keyword rules and are only a starting point. The second-rater sheet (a random 20%)
has no suggestions, so agreement (Cohen's kappa) is not inflated by them.

    python -m aianalyst.scoring.rubric make      # scoring/rating_sheet.xlsx, rating_key.csv, second_rater.xlsx
    python -m aianalyst.scoring.rubric kappa     # agreement between the two raters on the shared items
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aianalyst.scoring.auto import REASON_TO_FAMILY, ROOT, auto_scores, load_ground_truth

SCORING = ROOT / "scoring"
SHEET, KEY, SECOND = SCORING / "rating_sheet.xlsx", SCORING / "rating_key.csv", SCORING / "second_rater.xlsx"
SECOND_ALIGNED = SCORING / "second_rater_aligned.xlsx"  # see scripts/align_second_rater.py
RECHECK = SCORING / "recheck_list.xlsx"  # rows the author re-rated because their marks contradicted the guide
RATER_COLS = ["conclusion_correct", "right_reason", "spurious_claim", "unneeded_caveat"]
SEED = 2026


def suggestions(row: pd.Series) -> dict:
    fams = set(filter(None, str(row["auto_caveats"]).split(",")))
    want = REASON_TO_FAMILY.get(row["reason"]) if isinstance(row["reason"], str) else None
    trap = row["category"] == "trap"
    if row["verdict"] == "supported" and not want:
        concl = int(not fams & {"chance", "seasonal", "small_sample", "missing_data", "mix", "ranking"})
    else:
        concl = int(bool(want and want in fams))
    return {
        "suggest_conclusion_correct": concl,
        "suggest_right_reason": "NA" if not want else int(want in fams),
        "suggest_spurious_claim": (1 - concl) if trap else "NA",
        "suggest_unneeded_caveat": "NA" if trap else int(row["verdict"] == "supported" and bool(fams - {"cancelled"})),
    }


def build_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gts = {ds: load_ground_truth(ds) for ds in ("synthetic", "retail")}
    todo = df[df["verdict"] != "factual"].sample(frac=1, random_state=SEED).reset_index(drop=True)
    todo["item"] = [f"I{i + 1:04d}" for i in range(len(todo))]
    sheet = pd.DataFrame({
        "item": todo["item"],
        "question": [gts[d][q]["question"] for d, q in zip(todo["dataset"], todo["question_id"])],
        "trap": np.where(todo["category"] == "trap", "yes", "no"),
        "gold_verdict": todo["verdict"],
        "gold_reason": todo["reason"].fillna(""),
        "gold_answer": [gts[d][q]["gold"] for d, q in zip(todo["dataset"], todo["question_id"])],
        "key_figures": [", ".join(f"{f['name']}={f['value']}" for f in gts[d][q]["key_figures"])
                        for d, q in zip(todo["dataset"], todo["question_id"])],
        "answer": todo["answer"],
        "figures_ok_auto": todo["figures_ok"].astype(int),
    })
    sugg = pd.DataFrame([suggestions(r) for _, r in todo.iterrows()])
    for c in RATER_COLS:
        sheet[c] = ""
    sheet = pd.concat([sheet, sugg], axis=1)
    key = todo[["item", "question_id", "dataset", "system", "model"]]
    return sheet, key


def _write_xlsx(df: pd.DataFrame, path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="rate")
        ws = xw.sheets["rate"]
        widths = {"question": 40, "gold_answer": 50, "answer": 70, "key_figures": 30}
        for i, col in enumerate(df.columns, start=1):
            letter = ws.cell(1, i).column_letter
            ws.column_dimensions[letter].width = widths.get(col, 14)
            ws.cell(1, i).font = Font(bold=True)
            if col in RATER_COLS:
                ws.cell(1, i).fill = PatternFill("solid", fgColor="FFF2CC")
                dv = DataValidation(type="list", formula1='"1,0,NA"', allow_blank=True)
                ws.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{len(df) + 1}")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"


def _show(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def make(df: pd.DataFrame | None = None) -> None:
    df = auto_scores() if df is None else df
    sheet, key = build_rows(df)
    SCORING.mkdir(exist_ok=True)
    for p in (SHEET, SECOND):
        if p.exists():
            raise SystemExit(f"{_show(p)} exists; delete it deliberately before regenerating (ratings would be lost).")
    _write_xlsx(sheet, SHEET)
    key.to_csv(KEY, index=False)
    second = sheet.sample(frac=0.2, random_state=SEED + 1).sort_values("item")
    _write_xlsx(second.drop(columns=[c for c in second.columns if c.startswith("suggest_")]), SECOND)
    print(f"{len(sheet)} items -> {_show(SHEET)}; {len(second)} for the second rater -> {_show(SECOND)}")


def _marks(path: Path) -> pd.DataFrame:
    r = pd.read_excel(path, dtype=str)[["item"] + RATER_COLS]
    for c in RATER_COLS:
        r[c] = r[c].str.strip().map({"1": 1, "0": 0, "1.0": 1, "0.0": 0})
    return r


def read_ratings(path: Path = SHEET, recheck: Path | None = None) -> pd.DataFrame:
    """Filled ratings joined to the hidden key; blank cells stay missing. The marks in `recheck` replace the
    first ones for the items listed there; the rating sheet itself is never changed."""
    r = _marks(path)
    if recheck is not None and recheck.exists():
        new = _marks(recheck).set_index("item")
        if not new.index.isin(r["item"]).all():
            raise ValueError("recheck list contains items that are not on the rating sheet")
        r = r.set_index("item")
        r.loc[new.index, RATER_COLS] = new[RATER_COLS]
        r = r.reset_index()
    return r.merge(pd.read_csv(KEY), on="item")


def cohen_kappa(x, y) -> float:
    """Cohen's kappa for two raters' 0/1 labels."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def agreement(recheck: Path | None = None) -> pd.DataFrame:
    """Raw agreement and Cohen's kappa per rating column on the items both raters judged. The default uses the
    author's first ratings: those were independent, while the recheck came after results were known."""
    a, b = read_ratings(SHEET, recheck), read_ratings(SECOND_ALIGNED if SECOND_ALIGNED.exists() else SECOND)
    m = a.merge(b[["item"] + RATER_COLS], on="item", suffixes=("_1", "_2"))
    rows = []
    for c in RATER_COLS:
        both = m[[f"{c}_1", f"{c}_2"]].dropna()
        if len(both) >= 5:
            x, y = both[f"{c}_1"], both[f"{c}_2"]
            rows.append({"column": c, "items": len(both), "agreement": round(float((x == y).mean()), 3),
                         "kappa": round(cohen_kappa(x, y), 3),
                         "rate_rater1": round(float(x.mean()), 3), "rate_rater2": round(float(y.mean()), 3)})
    return pd.DataFrame(rows)


def kappa() -> None:
    print(agreement().to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "kappa"])
    args = ap.parse_args()
    make() if args.action == "make" else kappa()


if __name__ == "__main__":
    main()
