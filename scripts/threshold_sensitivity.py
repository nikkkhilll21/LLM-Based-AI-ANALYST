"""Do the verifier's labels depend on its thresholds? (methodology Section 4)

Re-runs the frozen verifier on every plan condition P executed in the full run, first with the frozen
thresholds (which must reproduce the logged labels), then with alpha = 0.01 and n = 50. No LLM is
involved, so this shows how the labels move, not how the final wording would change.

    python scripts/threshold_sensitivity.py      # results/threshold_sensitivity.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aianalyst import semantic  # noqa: E402
from aianalyst.pipeline import verifier  # noqa: E402
from aianalyst.pipeline.executor import execute  # noqa: E402
from aianalyst.pipeline.plan import AnalysisPlan  # noqa: E402
from aianalyst.scoring.auto import load_ground_truth  # noqa: E402

SETTINGS = {"frozen": {}, "alpha_0.01": {"ALPHA": 0.01}, "n_50": {"N_WEAK": 50},
            "both": {"ALPHA": 0.01, "N_WEAK": 50}}
rows = []
for ds in ("synthetic", "retail"):
    sl, con, gt = semantic.load(ds), semantic.connect(ds), load_ground_truth(ds)
    for f in sorted((ROOT / "runs" / ds).glob("P__*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["error"]:
                continue
            plan = AnalysisPlan(**{k: v for k, v in r["plan"].items() if k in AnalysisPlan.model_fields})
            ex = execute(con, sl, plan)
            for name, values in SETTINGS.items():
                old = {k: getattr(verifier, k) for k in values}
                for k, v in values.items():
                    setattr(verifier, k, v)
                labels = [v.label for v in verifier.verify(con, sl, ex)]
                for k, v in old.items():
                    setattr(verifier, k, v)
                rows.append({"dataset": ds, "model": r["model"], "question_id": r["question_id"],
                             "category": gt[r["question_id"]]["category"], "verdict": gt[r["question_id"]]["verdict"],
                             "setting": name, "labels": "|".join(labels), "logged": "|".join(v["label"] for v in r["verifier"])})
df = pd.DataFrame(rows)
base = df[df["setting"] == "frozen"]
assert (base["labels"] == base["logged"]).all(), "frozen thresholds do not reproduce the logged labels"
df["claims"] = df["labels"].str.count(r"\|") + 1
df["claims_changed"] = [sum(a != b for a, b in zip(x.split("|"), y.split("|"))) for x, y in zip(df["labels"], df["logged"])]
df["answer_changed"] = df["claims_changed"] > 0
df.to_csv(ROOT / "results" / "threshold_sensitivity.csv", index=False)
print(df.groupby("setting", sort=False).agg(answers=("answer_changed", "size"), answers_changed=("answer_changed", "sum"),
                                            claims=("claims", "sum"), claims_changed=("claims_changed", "sum")))
ch = df[df["answer_changed"] & (df["setting"] == "both")]
print(ch[["model", "question_id", "category", "verdict", "logged", "labels"]].to_string())
