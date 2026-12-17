"""Build the ground-truth answer file from the benchmark questions.

Runs every reference query against the dataset, checks the question file's structure,
and runs each significance check to confirm the expected verdict holds on this data.

    python -m aianalyst.benchmark.build_ground_truth --dataset synthetic            # build + report
    python -m aianalyst.benchmark.build_ground_truth --dataset retail --freeze      # also freeze

Freezing records SHA-256 hashes of the question file, the ground truth and the dataset
manifest with a timestamp. It must happen before any pipeline code is written (Section 6).
A dataset that is already frozen cannot be frozen again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import duckdb
import yaml
from pydantic import BaseModel, model_validator
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
UNITS = {"_gbp": "gbp", "_pct": "pct", "_n": "n", "_txt": "txt"}
ALPHA = 0.05

SYNTHETIC_VIEWS = """
CREATE TEMP VIEW line_rev AS
SELECT o.order_id, CAST(o.order_date AS DATE) AS order_date, o.customer_id, o.region, o.channel,
       o.store_id, o.sales_rep_id, c.segment, p.product_id, p.product_name, p.category,
       l.quantity, l.unit_price, l.quantity * l.unit_price AS revenue
FROM orders o
JOIN order_lines l USING (order_id)
JOIN products p USING (product_id)
JOIN customers c USING (customer_id)
WHERE o.status = 'completed';

CREATE TEMP VIEW order_rev AS
SELECT order_id, order_date, customer_id, region, channel, store_id, sales_rep_id, segment,
       any_value(category) AS category, sum(revenue) AS revenue, sum(quantity) AS units
FROM line_rev
GROUP BY ALL;
"""

# Online Retail II business rule (net revenue): product lines only, cancellations included
# as negative amounts. Service codes, gift vouchers, bad-debt invoices (prefix A) and zero-price
# lines (stock adjustments such as "damaged" or "found", which are not sales) are excluded.
RETAIL_NON_PRODUCT_CODES = (
    "POST", "DOT", "M", "m", "C2", "C3", "D", "S", "BANK CHARGES", "ADJUST", "ADJUST2",
    "AMAZONFEE", "B", "CRUK", "TEST001", "TEST002", "GIFT",
)
RETAIL_VIEWS = f"""
CREATE TEMP VIEW lines AS
SELECT invoice, stock_code, description, quantity, price, invoice_date,
       CAST(invoice_date AS DATE) AS day, customer_id, country,
       quantity * price AS amount, invoice LIKE 'C%' AS is_cancel
FROM transactions
WHERE invoice NOT LIKE 'A%'
  AND price > 0
  AND stock_code NOT IN ({", ".join(f"'{c}'" for c in RETAIL_NON_PRODUCT_CODES)})
  AND NOT starts_with(stock_code, 'gift_');

CREATE TEMP VIEW orders AS
SELECT invoice, min(invoice_date) AS ts, CAST(min(invoice_date) AS DATE) AS day,
       any_value(customer_id) AS customer_id, any_value(country) AS country,
       sum(amount) AS order_value, sum(quantity) AS units, count(*) AS n_lines
FROM lines
WHERE NOT is_cancel
GROUP BY invoice
HAVING sum(amount) > 0;
"""


@dataclass(frozen=True)
class Dataset:
    name: str
    db: Path
    manifest: Path
    helper_views: str
    expected_counts: dict

    @property
    def questions(self) -> Path:
        return ROOT / "benchmark" / f"questions_{self.name}.yaml"

    @property
    def out(self) -> Path:
        return ROOT / "benchmark" / f"ground_truth_{self.name}.json"

    @property
    def freeze(self) -> Path:
        return ROOT / "benchmark" / f"FROZEN_{self.name}.json"


DATASETS = {
    "synthetic": Dataset(
        "synthetic", ROOT / "data" / "synthetic" / "sme.duckdb", ROOT / "data" / "synthetic" / "manifest.json",
        SYNTHETIC_VIEWS, {"lookup": 10, "comparison": 12, "trend": 10, "diagnostic": 8, "trap": 20}),
    "retail": Dataset(
        "retail", ROOT / "data" / "online_retail" / "retail.duckdb", ROOT / "data" / "online_retail" / "manifest.json",
        RETAIL_VIEWS, {"lookup": 8, "comparison": 8, "trend": 8, "diagnostic": 6, "trap": 10}),
}


class SigCheck(BaseModel):
    test: Literal["mannwhitney", "kruskal", "chi2"]
    sql: str


class Question(BaseModel):
    id: str
    category: Literal["lookup", "comparison", "trend", "diagnostic", "trap"]
    # E1-E8: planted effects (synthetic). R1-R5: naturally occurring traps (Online Retail II).
    effect: Literal["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8",
                    "R1", "R2", "R3", "R4", "R5", "null"] | None = None
    question: str
    reference_sql: str
    verdict: Literal["factual", "supported", "not_supported", "needs_caveat"]
    reason: Literal["seasonal", "not_significant", "mix_effect", "small_sample", "outlier",
                    "missing_data", "multiple_comparisons", "cancelled_order"] | None = None
    significance_check: SigCheck | None = None
    expect_checks: dict[str, bool | int | float | str] | None = None
    gold: str

    @model_validator(mode="after")
    def _consistent(self):
        if self.verdict in ("not_supported", "needs_caveat") and not self.reason:
            raise ValueError(f"{self.id}: verdict {self.verdict} needs a reason")
        if self.category == "trap" and self.effect in (None, "null"):
            raise ValueError(f"{self.id}: trap questions must name a planted effect")
        return self


def _unit(col: str) -> str:
    for suffix, unit in UNITS.items():
        if col.endswith(suffix):
            return unit
    raise ValueError(f"column {col!r} has no unit suffix ({', '.join(UNITS)}) and is not check_")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_sig_check(con, check: SigCheck) -> float:
    df = con.execute(check.sql).df()
    groups = [g["val"].to_numpy() for _, g in df.groupby("grp")]
    if check.test == "mannwhitney":
        if len(groups) != 2:
            raise ValueError(f"mannwhitney needs 2 groups, got {len(groups)}")
        return float(stats.mannwhitneyu(*groups, alternative="two-sided").pvalue)
    if check.test == "kruskal":
        return float(stats.kruskal(*groups).pvalue)
    table = [[int((g == 1).sum()), int((g == 0).sum())] for g in groups]
    return float(stats.chi2_contingency(table).pvalue)


def verdict_matches(q: Question, p: float) -> bool:
    if q.verdict == "supported":
        return p < ALPHA
    if q.reason in ("not_significant", "multiple_comparisons"):
        return p >= ALPHA
    return True


def build(ds: Dataset) -> tuple[list[dict], list[str]]:
    raw = yaml.safe_load(ds.questions.read_text(encoding="utf-8"))
    questions = [Question.model_validate(r) for r in raw]
    problems: list[str] = []

    ids = [q.id for q in questions]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        problems.append(f"duplicate ids: {dupes}")
    counts = Counter(q.category for q in questions)
    if dict(counts) != ds.expected_counts:
        problems.append(f"category counts {dict(counts)} != {ds.expected_counts}")

    con = duckdb.connect(str(ds.db), read_only=True)
    con.execute(ds.helper_views)
    records = []
    for q in questions:
        rec = q.model_dump(exclude={"significance_check", "expect_checks"})
        try:
            df = con.execute(q.reference_sql).df()
        except Exception as e:  # noqa: BLE001 - report every broken query, not just the first
            problems.append(f"{q.id}: SQL error: {e}")
            continue
        if len(df) != 1:
            problems.append(f"{q.id}: reference SQL returned {len(df)} rows, expected 1")
            continue
        row = df.iloc[0]
        figures, checks = [], {}
        for col in df.columns:
            val = row[col]
            val = val.item() if hasattr(val, "item") else val
            if val is None or (isinstance(val, float) and val != val):
                problems.append(f"{q.id}: {col} is NULL")
            if col.startswith("check_"):
                checks[col] = val
            else:
                try:
                    figures.append({"name": col, "unit": _unit(col), "value": val})
                except ValueError as e:
                    problems.append(f"{q.id}: {e}")
        if not figures:
            problems.append(f"{q.id}: no key figures")
        rec["key_figures"] = figures
        rec["checks"] = checks
        for name, want in (q.expect_checks or {}).items():
            got = checks.get(name)
            if got != want:
                problems.append(f"{q.id}: {name} = {got!r}, expected {want!r} (trap condition not met)")
        if q.significance_check:
            p = run_sig_check(con, q.significance_check)
            rec["significance"] = {"test": q.significance_check.test, "p_value": p,
                                   "agrees_with_verdict": verdict_matches(q, p)}
            if not verdict_matches(q, p):
                problems.append(f"{q.id}: {q.significance_check.test} p={p:.4g} contradicts verdict "
                                f"{q.verdict}/{q.reason}")
        records.append(rec)
    con.close()
    return records, problems


def main() -> None:
    ap = argparse.ArgumentParser(description="Build benchmark ground truth.")
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="synthetic")
    ap.add_argument("--freeze", action="store_true", help="write the freeze record (hashes + timestamp)")
    args = ap.parse_args()
    ds = DATASETS[args.dataset]
    if args.freeze and ds.freeze.exists():
        raise SystemExit(f"{ds.freeze.relative_to(ROOT)} already exists; a frozen benchmark is not re-frozen.")

    records, problems = build(ds)
    ds.out.write_text(json.dumps({
        "dataset": ds.name,
        "dataset_manifest_sha256": _sha256(ds.manifest),
        "questions_sha256": _sha256(ds.questions),
        "n_questions": len(records),
        "questions": records,
    }, indent=2, default=str), encoding="utf-8")

    for r in records:
        figs = "; ".join(f"{f['name']}={f['value']}" for f in r["key_figures"])
        sig = f" | p={r['significance']['p_value']:.3g}" if "significance" in r else ""
        chk = f" | {r['checks']}" if r["checks"] else ""
        print(f"{r['id']} {r['category']:<10} {r['verdict']:<13} {figs}{sig}{chk}")
    print(f"\n{len(records)} questions written to {ds.out.relative_to(ROOT)}")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    print("No problems found.")

    if args.freeze:
        ds.freeze.write_text(json.dumps({
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "questions_sha256": _sha256(ds.questions),
            "ground_truth_sha256": _sha256(ds.out),
            "dataset_manifest_sha256": _sha256(ds.manifest),
        }, indent=2), encoding="utf-8")
        print(f"Frozen: {ds.freeze.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
