"""Metrics M1-M6 per system and model, and the hypothesis tests (methodology Sections 8-9).

    python -m aianalyst.scoring.analyze      # results/answers_scored.csv, summary.csv, hypotheses.csv, report.md

Runs with or without ratings: questions that need a rating count as missing until the sheet is filled,
and the report states how many are covered.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from aianalyst.scoring.auto import RESULTS, ROOT, auto_scores
from aianalyst.scoring.rubric import KEY, RATER_COLS, RECHECK, SHEET, agreement, read_ratings

SMALL, MEDIUM = "qwen3:4b-instruct", "qwen3:8b"
UNNEEDED = {"seasonal", "chance", "small_sample", "outlier", "mix", "ranking", "missing_data"}
BOOT = 10_000


def build_table(run_dir: Path = ROOT / "runs", ratings: Path | None = SHEET,
                recheck: Path | None = None) -> pd.DataFrame:
    df = auto_scores(run_dir)
    if df.empty:
        return df
    if ratings is not None and ratings.exists() and KEY.exists():
        r = read_ratings(ratings, recheck).drop(columns="item")
        df = df.merge(r, on=["question_id", "dataset", "system", "model"], how="left")
    for c in RATER_COLS:
        if c not in df:
            df[c] = np.nan
    trap = df["category"] == "trap"
    factual = df["verdict"] == "factual"
    auto_fa = df["auto_caveats"].fillna("").map(lambda s: bool(set(filter(None, s.split(","))) & UNNEEDED))
    df["m1_correct"] = np.where(factual, df["figures_ok"].astype(float), df["conclusion_correct"])
    # strict version: the right conclusion for the wrong reason does not count
    df["m1_strict"] = df["m1_correct"].where(~(~factual & (df["right_reason"] == 0)), 0.0).where(df["m1_correct"].notna())
    df["m2_hallucinated"] = df["hallucinated"].astype(float)
    df["m3_spurious"] = np.where(trap, df["spurious_claim"], np.nan)
    df["m4_recall"] = np.where(trap, df["right_reason"], np.nan)
    df["m4_false_alarm"] = np.where(trap, np.nan, np.where(factual, auto_fa.astype(float), df["unneeded_caveat"]))
    df["m5_exec_ok"] = df["exec_ok"].map({True: 1.0, False: 0.0})
    return df


def _fmt_ci(lo: float, hi: float) -> str:
    return "" if np.isnan(lo) else f"{lo:.3f} to {hi:.3f}"


def _ci(x: pd.Series, rng) -> str:
    """95% percentile-bootstrap interval of a rate, as text."""
    x = x.dropna().to_numpy(float)
    if len(x) < 2:
        return ""
    means = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return _fmt_ci(*np.percentile(means, [2.5, 97.5]))


def _diff_ci(a: pd.Series, b: pd.Series, rng) -> str:
    """95% bootstrap interval of the paired difference rate_a - rate_b (questions resampled as pairs)."""
    d = (a.to_numpy(float) - b.to_numpy(float))
    if len(d) < 2:
        return ""
    means = rng.choice(d, size=(BOOT, len(d)), replace=True).mean(axis=1)
    return _fmt_ci(*np.percentile(means, [2.5, 97.5]))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    out = []
    for (s, m), g in df.groupby(["system", "model"], sort=False):
        row = {"system": s, "model": m, "answers": len(g)}
        for col in ["m1_correct", "m2_hallucinated", "m3_spurious", "m4_recall", "m4_false_alarm", "m5_exec_ok"]:
            row[col] = round(g[col].mean(), 3) if g[col].notna().any() else np.nan
            row[f"{col}_n"] = int(g[col].notna().sum())
            if col in ("m1_correct", "m2_hallucinated", "m3_spurious"):
                row[f"{col}_ci"] = _ci(g[col], rng)
        row["m6_seconds_median"] = round(g["seconds"].median(), 1)   # median: a few hung queries skew the mean
        row["m6_seconds_mean"] = round(g["seconds"].mean(), 1)
        row["m6_tokens"] = round((g["prompt_tokens"] + g["output_tokens"]).mean())
        out.append(row)
    order = {"B0": 0, "B1": 1, "A1": 2, "A2": 3, "P": 4}
    return pd.DataFrame(out).sort_values(["model", "system"], key=lambda c: c.map(order) if c.name == "system" else c)


def paired(df, metric, a, b, subset=None):
    """Align two (system, model) conditions on the same questions; drop pairs with a missing value."""
    d = df if subset is None else df[subset(df)]
    x = d[(d["system"] == a[0]) & (d["model"] == a[1])].set_index(["dataset", "question_id"])[metric]
    y = d[(d["system"] == b[0]) & (d["model"] == b[1])].set_index(["dataset", "question_id"])[metric]
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1).dropna()
    return j["a"].astype(int), j["b"].astype(int)


def mcnemar(a, b, alternative="two-sided") -> dict:
    """Exact McNemar: binomial test on the discordant pairs. n10 = a 1 & b 0, n01 = a 0 & b 1."""
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(n10, n10 + n01, 0.5, alternative=alternative).pvalue if n10 + n01 else 1.0
    return {"pairs": len(a), "rate_a": round(a.mean(), 3) if len(a) else np.nan,
            "rate_b": round(b.mean(), 3) if len(b) else np.nan, "n10": n10, "n01": n01, "p": float(p)}


def hypotheses(df: pd.DataFrame) -> pd.DataFrame:
    traps = lambda d: d["category"] == "trap"          # noqa: E731
    normal = lambda d: d["category"] != "trap"         # noqa: E731
    tests = []
    for m in (SMALL, MEDIUM):
        tests += [
            ("H1", "M1 accuracy", "A1", "B1", m, m, "m1_correct", None, "two-sided"),
            ("H1", "M2 hallucinated numbers", "A1", "B1", m, m, "m2_hallucinated", None, "two-sided"),
            ("H2a", "M3 spurious claims (traps)", "P", "A1", m, m, "m3_spurious", traps, "two-sided"),
            ("H2a", "M4 false alarms (normal questions)", "P", "A1", m, m, "m4_false_alarm", normal, "two-sided"),
            ("H2b", "M3 spurious claims (traps)", "P", "A2", m, m, "m3_spurious", traps, "two-sided"),
        ]
    # H3: is the small model in P worse than the medium model in B1? (one-sided: B1 better)
    tests.append(("H3", "M1 accuracy, P small vs B1 medium", "P", "B1", SMALL, MEDIUM, "m1_correct", None, "less"))
    rows = []
    rng = np.random.default_rng(7)
    for h, what, sa, sb, ma, mb, metric, subset, alt in tests:
        a, b = paired(df, metric, (sa, ma), (sb, mb), subset)
        res = mcnemar(a, b, alt)
        diff = round(float(a.mean() - b.mean()), 3) if len(a) else np.nan
        rows.append({"hypothesis": h, "outcome": what, "a": f"{sa} ({ma})", "b": f"{sb} ({mb})",
                     "alternative": alt, **res, "diff_a_minus_b": diff, "diff_ci95": _diff_ci(a, b, rng)})
    out = pd.DataFrame(rows)
    testable = out["pairs"] > 0
    out["p_holm"] = np.nan
    if testable.any():
        out.loc[testable, "p_holm"] = multipletests(out.loc[testable, "p"], method="holm")[1]
    return out.round({"p": 4, "p_holm": 4})


def contradictory(df: pd.DataFrame) -> pd.Series:
    """Trap rows whose marks cannot all hold under the rating guide: fell for the trap, yet the conclusion
    or the reason is marked correct."""
    return (df["category"] == "trap") & (df["spurious_claim"] == 1) & (
        (df["conclusion_correct"] == 1) | (df["right_reason"] == 1))


def robustness(df: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    """The rating-based tests again under other readings of the marks. `df` holds the final marks (after the
    author's recheck), `first` the marks as first given."""
    bad, out = contradictory(first), []
    left_out = first.copy()
    left_out.loc[bad, ["m1_correct", "m3_spurious"]] = np.nan
    for name, d in {"final marks": df, "first marks": first, "first marks, contradictory rows left out": left_out,
                    "final marks, right reason required": df.assign(m1_correct=df["m1_strict"])}.items():
        h = hypotheses(d)
        h.insert(0, "variant", name)
        out.append(h[h["outcome"].str.contains("M1|M3")])
    return pd.concat(out, ignore_index=True)


def breakdown(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Accuracy (M1) per condition within each dataset or question category."""
    t = df.pivot_table(index=["model", "system"], columns=by, values="m1_correct", aggfunc="mean").round(3)
    return t.reindex([(m, s) for m in (SMALL, MEDIUM) for s in ("B0", "B1", "A1", "A2", "P")]).dropna(how="all").reset_index()


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    fmt = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def report(df, summ, hyp, first=None) -> str:
    need = df["verdict"] != "factual"
    rated = df.loc[need, "conclusion_correct"].notna().sum()
    lines = [
        "# Results", "",
        f"{len(df)} answers scored ({df['question_id'].nunique()} questions). "
        f"Ratings filled for {rated} of {int(need.sum())} answers that need one.", "",
        "## Summary by system and model", "", md_table(summ), "",
        "## Hypothesis tests (exact McNemar, Holm-corrected)", "",
        "n10 = pairs where the first condition scores 1 and the second 0; n01 the reverse. "
        "For M2 and M3 a 1 is bad, for M1 a 1 is good. diff_ci95 is a paired bootstrap interval of the difference. "
        "H3 is one-sided as pre-specified: alternative 'less' asks whether P (small) is worse than B1 (medium); "
        "a large p means no evidence that it is worse, and the interval shows how much worse it could plausibly be.",
        "", md_table(hyp), "",
        "## Accuracy by dataset", "", md_table(breakdown(df, "dataset")), "",
        "## Accuracy by question category", "", md_table(breakdown(df, "category")), "",
    ]
    if rated:
        first = df if first is None else first
        lines += [f"## Robustness to the marks ({int(contradictory(first).sum())} contradictory rows at first, "
                  f"{int(contradictory(df).sum())} after the recheck)", "",
                  md_table(robustness(df, first)[["variant", "hypothesis", "a", "b", "pairs", "rate_a", "rate_b", "p",
                                           "p_holm", "diff_ci95"]]), ""]
    return "\n".join(lines)


def main() -> None:
    df, first = build_table(recheck=RECHECK), build_table()
    if df.empty:
        raise SystemExit("no scored answers yet (runs/<dataset>/*.jsonl)")
    RESULTS.mkdir(exist_ok=True)
    summ, hyp = summary(df), hypotheses(df)
    df.to_csv(RESULTS / "answers_scored.csv", index=False)
    summ.to_csv(RESULTS / "summary.csv", index=False)
    hyp.to_csv(RESULTS / "hypotheses.csv", index=False)
    robustness(df, first).to_csv(RESULTS / "robustness.csv", index=False)
    df.loc[df["hallucinated"], ["dataset", "question_id", "system", "model", "ungrounded_numbers", "answer"]].to_csv(
        RESULTS / "m2_flagged_answers.csv", index=False)
    text = report(df, summ, hyp, first)
    if SHEET.exists():
        agree = agreement()
        if len(agree):
            agree.to_csv(RESULTS / "rater_agreement.csv", index=False)
            text += "\n## Agreement between the two raters (first marks)\n\n" + md_table(agree) + "\n"
            text += "\n## Agreement after the author's recheck\n\n" + md_table(agreement(RECHECK)) + "\n"
    (RESULTS / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
