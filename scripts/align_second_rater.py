"""Repair the second rater's sheet, whose marks were pasted one column too far to the right.

Evidence, asserted below before anything is written: the 'conclusion_correct' column is an exact copy of
the pre-filled 'figures_ok_auto' column, there is an extra unnamed last column, and after moving the marks
one column left every NA falls exactly where the rating guide requires it. No mark is changed.
The original stays in scoring/second_rater.xlsx; the result is scoring/second_rater_aligned.xlsx.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aianalyst.scoring.rubric import RATER_COLS, SECOND, SECOND_ALIGNED, _write_xlsx  # noqa: E402

raw = pd.read_excel(SECOND, dtype=str, keep_default_na=False)
extra = raw.columns[-1]
assert extra.startswith("Unnamed"), "sheet has no extra column; nothing to repair"
assert (raw["conclusion_correct"] == raw["figures_ok_auto"]).all()
shifted = raw[["right_reason", "spurious_claim", "unneeded_caveat", extra]].copy()
shifted.columns = RATER_COLS
trap, has_reason = raw["trap"] == "yes", raw["gold_reason"].str.strip() != ""
assert ((shifted["spurious_claim"] == "NA") == ~trap).all()
assert ((shifted["unneeded_caveat"] == "NA") == trap).all()
assert ((shifted["right_reason"] == "NA") == ~has_reason).all()
assert shifted["conclusion_correct"].isin(["0", "1"]).all()
out = raw.drop(columns=[extra])
out[RATER_COLS] = shifted
_write_xlsx(out, SECOND_ALIGNED)
print(f"realigned {len(out)} rows -> {SECOND_ALIGNED.relative_to(ROOT)}")
