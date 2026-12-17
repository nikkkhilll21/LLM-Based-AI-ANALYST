"""Recheck benchmark questions by hand: show the question, its gold answer and reference SQL,
re-run the SQL live against the database, and compare with the frozen answer key.

Read-only: it never changes the questions, the answer key or the data.

    python scripts/check_question.py S041              # one question (dataset from the id: S = synthetic, R = retail)
    python scripts/check_question.py S041 S045 R033    # several
    python scripts/check_question.py --all              # every question, one line each
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aianalyst.benchmark.build_ground_truth import DATASETS, run_sig_check, SigCheck  # noqa: E402


def same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return str(a) == str(b)


def load(ds_name: str):
    ds = DATASETS[ds_name]
    questions = {q["id"]: q for q in yaml.safe_load(ds.questions.read_text(encoding="utf-8"))}
    frozen = {q["id"]: q for q in json.loads(ds.out.read_text(encoding="utf-8"))["questions"]}
    con = duckdb.connect(str(ds.db), read_only=True)
    con.execute(ds.helper_views)
    return questions, frozen, con


def check(qid: str, cache: dict, verbose: bool) -> bool:
    ds_name = "synthetic" if qid.startswith("S") else "retail"
    if ds_name not in cache:
        cache[ds_name] = load(ds_name)
    questions, frozen, con = cache[ds_name]
    if qid not in questions:
        print(f"{qid}: no such question")
        return False
    q, f = questions[qid], frozen[qid]
    row = con.execute(q["reference_sql"]).df().iloc[0].to_dict()
    frozen_vals = {x["name"]: x["value"] for x in f["key_figures"]} | f.get("checks", {})
    matches = all(same(row[k], v) for k, v in frozen_vals.items())

    if not verbose:
        figs = ", ".join(f"{x['name']}={x['value']}" for x in f["key_figures"])
        print(f"{qid} {'MATCH' if matches else 'DIFFERENT'}  {q['verdict']:<13} {figs}")
        return matches

    line = "=" * 90
    print(f"{line}\n{qid}  ({ds_name} shop, category: {q['category']}"
          f"{', trap effect ' + q['effect'] if q.get('effect') else ''})\n{line}")
    print(f"QUESTION : {q['question']}")
    print(f"VERDICT  : {q['verdict']}" + (f"  (reason: {q['reason']})" if q.get("reason") else ""))
    print(f"GOLD     : {q['gold']}\n")
    print("REFERENCE SQL (run against data/" + ("synthetic/sme.duckdb" if ds_name == "synthetic"
                                               else "online_retail/retail.duckdb") + "):")
    print("    " + q["reference_sql"].strip().replace("\n", "\n    ") + "\n")
    print(f"{'figure':<45}{'live result':>20}{'frozen key':>20}")
    for k, v in frozen_vals.items():
        print(f"{k:<45}{str(row[k]):>20}{str(v):>20}  {'ok' if same(row[k], v) else 'DIFFERENT'}")
    if q.get("significance_check"):
        sc = SigCheck.model_validate(q["significance_check"])
        p = run_sig_check(con, sc)
        print(f"\nSignificance check ({sc.test}): p = {p:.4g}  ->  "
              f"{'real difference' if p < 0.05 else 'could be chance'} at alpha 0.05")
    print(f"\nRESULT: {'live data reproduces the frozen answer' if matches else 'MISMATCH - tell your supervisor/Claude'}\n")
    return matches


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Recheck benchmark questions against the data.")
    ap.add_argument("ids", nargs="*", help="question ids such as S041 or R033")
    ap.add_argument("--all", action="store_true", help="check every question, one line each")
    args = ap.parse_args()
    cache: dict = {}
    if args.all:
        ids = []
        for ds in ("synthetic", "retail"):
            ids += [q["id"] for q in yaml.safe_load(DATASETS[ds].questions.read_text(encoding="utf-8"))]
        ok = sum(check(i, cache, verbose=False) for i in ids)
        print(f"\n{ok} of {len(ids)} questions reproduce their frozen answers.")
    elif args.ids:
        for i in args.ids:
            check(i.upper(), cache, verbose=True)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
