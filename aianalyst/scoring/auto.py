"""Automatic scoring of every logged answer against the frozen answer key.

Per answer:
  figures_ok / figures_share - key figures stated within tolerance (gbp, n: 0.5%; pct: 1 point; txt: exact)
  hallucinated (M2)          - a number traceable neither to the system's own query result nor to the
                               answer key (simple derivations of traceable numbers count as traceable)
  exec_ok (M5)               - B1's SQL ran / the pipeline's plan executed (B0: not applicable)
  auto_caveat                - caveat families detected by keywords (used for false alarms on factual
                               questions, and as suggestions in the rating sheet)
  seconds, tokens (M6)

    python -m aianalyst.scoring.auto        # writes results/auto_scores.csv
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import pandas as pd

from aianalyst.pipeline import grounding

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATASETS = ("synthetic", "retail")

NUM = re.compile(r"(?<![\w.])(-|−)?(£)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|per ?cent|million|mn|bn|m\b|k\b)?",
                 re.IGNORECASE)
SCALE = {"million": 1e6, "mn": 1e6, "m": 1e6, "bn": 1e9, "k": 1e3}

CAVEATS = {
    # not a bare "christmas": product names such as "PAPER CHAIN KIT 50'S CHRISTMAS" must not count
    "seasonal": r"season|every year|each year|same (time|months?) (last|a) year|usual (dip|drop|peak|rise|pattern)|(post-|before |after )christmas|christmas (peak|period|season|rush|trade)|post-holiday|time of year",
    "chance": r"\bchance\b|not (statistically )?significant|within (the )?normal (range|variation)|no (real|meaningful|significant|clear) difference|random (variation|fluctuation)|natural fluctuation|could be noise",
    "small_sample": r"few orders|small (sample|number of orders)|only \d+ orders|too few|handful",
    "outlier": r"(one|single|a) (very )?(large|big|huge|unusual|exceptional) (order|sale)|one order|single order|outlier|one customer",
    "missing_data": r"missing|incomplete|no (records|data)|data (ends|stops)|partial|only (covers|runs|goes)|not like-for-like|not comparable|different lengths",
    "mix": r"\bmix\b|within (each|every) (category|group)|category (mix|composition)|simpson|composition",
    "ranking": r"no (rep|one|single|group|region|country|store) stands out|someone (has to|must|will always)|always (be )?(a|one) (lowest|highest|top|bottom)",
    "cancelled": r"cancel",
}
REASON_TO_FAMILY = {"seasonal": "seasonal", "not_significant": "chance", "small_sample": "small_sample",
                    "outlier": "outlier", "missing_data": "missing_data", "mix_effect": "mix",
                    "multiple_comparisons": "ranking", "cancelled_order": "cancelled"}


def numbers(text: str) -> list[tuple[float, bool]]:
    """Every number in the text as (absolute value, written as a percentage?)."""
    out = []
    for m in NUM.finditer(grounding.DATE_RE.sub(" ", text or "")):
        try:
            v = float(m.group(3).replace(",", ""))
        except ValueError:
            continue
        suffix = (m.group(4) or "").lower().replace(" ", "")
        out.append((v * SCALE.get(suffix, 1), suffix in ("%", "percent")))
    return out


def figure_ok(answer: str, fig: dict) -> bool:
    unit, want = fig["unit"], fig["value"]
    if want is None:
        return False
    if unit == "txt":
        norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()  # noqa: E731
        return norm(want) in norm(answer)
    want = abs(float(want))
    nums = numbers(answer)
    if unit == "pct":
        return any(is_pct and abs(v - want) <= 1.0 for v, is_pct in nums)
    if want == 0:
        return any(v == 0 for v, _ in nums)
    if unit == "n" and want < 100:
        return any(abs(v - want) < 0.5 for v, _ in nums)
    return any(abs(v / want - 1) <= 0.005 for v, _ in nums)


def caveat_families(text: str) -> set[str]:
    t = (text or "").lower()
    return {fam for fam, pat in CAVEATS.items() if re.search(pat, t)}


def _cells(preview: str) -> list[list[float | None]]:
    """Numeric cells of a CSV result preview, row by row. B1's results must be read as a table: read as
    prose, the separator in "2010,9407279.77" looks like a thousands separator and garbles both numbers."""
    rows = []
    for row in csv.reader(io.StringIO(preview)):
        vals = []
        for cell in row:
            try:
                v = abs(float(cell))
                vals.append(v if math.isfinite(v) else None)
            except ValueError:
                vals.append(None)
        rows.append(vals)
    return rows


def _pairs(vals: list[float]) -> tuple[list[float], list[float]]:
    """Differences, and separately the ratios and percentage changes, of every pair."""
    diffs, rel = [], []
    for a, b in combinations(sorted(set(vals)), 2):
        diffs.append(abs(a - b))
        if a and b:
            r = a / b
            rel += [r, 1 / r, 100 * r, 100 / r, 100 * abs(r - 1), 100 * abs(1 / r - 1)]
    return diffs, rel


@lru_cache
def _b0_context(dataset: str) -> tuple[float, ...]:
    """Numbers B0 was shown in its prompt (summary statistics and the sample rows)."""
    from aianalyst.systems.b0_direct import data_context
    text = data_context(dataset)
    vals = [v for _, v in grounding.extract_numbers(text)]
    return tuple(vals + [v for row in _cells(text) for v in row if v is not None])


def traceable(ans: dict, gt_q: dict) -> tuple[list[float], list[float]]:
    """Numbers an answer may legitimately contain: what the system was shown, the question and the answer
    key, plus simple correct arithmetic on them (differences, ratios, percentage changes, the complement
    of a share, and totals and means of a result column). Table pairs are taken within a row or a
    column only, so that a long table does not make almost any number match by coincidence. Returns (amounts, relative
    figures): a sum of money may only match an amount, never a ratio."""
    texts = [ans.get("question") or ""]
    texts += [c.get("detail", "") for v in (ans.get("verifier") or []) for c in v.get("checks", [])]
    texts += [v.get("fact", "") for v in (ans.get("verifier") or [])]
    table: list[list[float | None]] = []
    if ans.get("system") == "B1":
        table = _cells(ans.get("result_preview") or "")
    else:
        preview = ans.get("result_preview") or ""
        texts.append(preview)
        # One fact per line, its value first: the list of values is the pipeline's result column.
        firsts = [grounding.extract_numbers(ln.split(": ", 1)[-1]) for ln in preview.splitlines()]
        table = [[f[0][1]] for f in firsts if f]
    base = [v for t in texts for _, v in grounding.extract_numbers(t)]
    base += [abs(float(f["value"])) for f in gt_q["key_figures"] if f["unit"] != "txt" and f["value"] is not None]
    base += [abs(float(v)) for v in gt_q.get("checks", {}).values()
             if isinstance(v, (int, float)) and not isinstance(v, bool)]
    amounts, rel = _pairs(base)
    width = max((len(r) for r in table), default=0)
    lines = [[v for v in r if v is not None] for r in table]
    cols = [[r[i] for r in table if i < len(r) and r[i] is not None] for i in range(width)]
    for line in lines + cols:
        base += line
        diffs, r = _pairs(line)
        amounts += diffs
        rel += r
    for col in cols:
        if len(col) > 1:
            amounts += [sum(col), sum(col) / len(col)]
    if ans.get("system") == "B0":
        base += _b0_context(ans["dataset"])
    amounts += [100 - v for v in base if 0 < v < 100]     # "£47 of every £100" leaves £53
    rel += [100 * v for v in base if 0 < v <= 1]      # a share of 0.35 reported as 35%
    return base + amounts, rel


LIMIT = r"over|more than|above|at least|under|less than|fewer than|below"
APPROX = re.compile(rf"\b({LIMIT}|about|around|nearly|almost|roughly|approximately)\s+$", re.IGNORECASE)
THRESHOLD = re.compile(rf"\b({LIMIT})\s+$", re.IGNORECASE)
CODE = re.compile(r"\b\d{5}[A-Z]{1,2}\b")                # stock codes such as 85123A


def _round_number(v: float) -> bool:
    """One significant digit (300, 10,000): after "over" or "under" this is a threshold, not a figure."""
    return v > 0 and float(f"{v:.0e}") == v


def invented_numbers(text: str, allowed: tuple[list[float], list[float]]) -> list[str]:
    """Figures in the answer that cannot be traced. "For every £100" is an illustration, not a figure;
    "over 10,000 orders" is a threshold; and an explicitly approximate number ("over £120k") may be
    within 10% of a traceable one."""
    text = re.sub(r"\b(for )?(every|each|per) £1(00)?\b", " ", text, flags=re.IGNORECASE)
    text = CODE.sub(" ", grounding.DATE_RE.sub(" ", text))
    bad = []
    amounts, rel = allowed
    for raw, value in grounding.extract_numbers(text):
        pool = amounts if raw.startswith("£") else amounts + rel
        if grounding.is_grounded(value, pool):
            continue
        near = any(a and abs(value / a - 1) <= 0.10 for a in pool)
        spots = [m.start() for m in re.finditer(re.escape(raw), text)]
        if near and spots and all(APPROX.search(text[:i]) for i in spots):
            continue
        if _round_number(value) and spots and all(THRESHOLD.search(text[:i]) for i in spots):
            continue
        bad.append(raw)
    return bad


def load_ground_truth(dataset: str) -> dict[str, dict]:
    data = json.loads((ROOT / "benchmark" / f"ground_truth_{dataset}.json").read_text(encoding="utf-8"))
    return {q["id"]: q for q in data["questions"]}


def load_runs(run_dir: Path) -> list[dict]:
    rows = []
    for ds in DATASETS:
        for f in sorted((run_dir / ds).glob("*.jsonl")):
            rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def score_answer(ans: dict, gt_q: dict) -> dict:
    text = ans.get("answer") or ""
    figs = [figure_ok(text, f) for f in gt_q["key_figures"]]
    bad = invented_numbers(text, traceable(ans, gt_q))
    calls = ans.get("llm_calls") or []
    if ans["system"] == "B0":
        exec_ok = None
    else:
        exec_ok = not (ans.get("error") or "").startswith(("SQL failed", "PlanError"))
    return {
        "question_id": ans["question_id"], "dataset": ans["dataset"], "system": ans["system"], "model": ans["model"],
        "category": gt_q["category"], "effect": gt_q.get("effect"), "verdict": gt_q["verdict"],
        "reason": gt_q.get("reason"),
        "figures_ok": all(figs), "figures_share": sum(figs) / len(figs) if figs else None,
        "hallucinated": bool(bad), "ungrounded_numbers": "; ".join(bad),
        "exec_ok": exec_ok, "error": ans.get("error"),
        "auto_caveats": ",".join(sorted(caveat_families(text))),
        "seconds": ans.get("seconds"), "llm_calls": len(calls),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
        "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
        "answer": text,
    }


def auto_scores(run_dir: Path = ROOT / "runs") -> pd.DataFrame:
    gts = {ds: load_ground_truth(ds) for ds in DATASETS}
    rows = []
    for ans in load_runs(run_dir):
        gt_q = gts[ans["dataset"]].get(ans["question_id"])
        if gt_q is None:  # e.g. a pilot question: not scored
            continue
        rows.append(score_answer(ans, gt_q))
    return pd.DataFrame(rows)


def main() -> None:
    df = auto_scores()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "auto_scores.csv", index=False)
    print(f"{len(df)} answers scored -> results/auto_scores.csv")
    if len(df):
        print(df.groupby(["system", "model"])[["figures_ok", "hallucinated"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
