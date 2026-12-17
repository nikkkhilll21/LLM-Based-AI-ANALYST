# AI Analyst for SMEs (MSc thesis artefact)

An AI analyst for small shops that checks its own claims. A language model plans and writes, a
database computes every number, and a statistical verifier checks every claim before the owner sees it.
Everything runs on free, local models: no API key and no paid service.

![Pipeline: semantic layer, planner, executor, statistical verifier, narrator](thesis/figures/fig4_1_pipeline.png)

## What the study found

Five systems answered 100 business questions with two local models (1,000 runs). 30 of the questions are
traps: they invite a conclusion the data does not support.

| System | Right conclusion, 4B / 8B | Fell for the trap, 4B / 8B | Unneeded warning, 4B / 8B |
|---|---|---|---|
| B0 Direct LLM | 10% / 12% | 62% / 69% | 17% / 6% |
| B1 Text-to-SQL agent | 35% / 40% | 69% / 52% | 9% / 10% |
| A1 Pipeline without verifier | 52% / 54% | 38% / 62% | 6% / 4% |
| A2 Rules as instructions | 59% / 59% | 28% / 38% | 50% / 33% |
| **P Full pipeline** | **57% / 62%** | **24% / 28%** | **11% / 17%** |

None of the 11 planned tests is significant after the Holm correction (smallest adjusted p = 0.13), so the
trap result needs a larger study to confirm. Details: [results/report.md](results/report.md).

## Quick start

Needs Windows and Python 3.10 or later. Steps 1 to 3 need no AI model: they show the saved answers of the study.
Charts appear only for the datasets you have built (step 2) or downloaded (step 5).

1. Install the packages (see **Setup**).
2. Build the synthetic shop data (see **Synthetic SME dataset**).
3. Double-click `start_ui.bat` to browse the answers and the results.
4. For new questions, install Ollama and a model (see **Local LLM**).
5. For the real dataset, download it once (see **Online Retail II**). It is not included here.

![The interface with a saved answer open](thesis/figures/ui/ui_answer.png)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Local LLM (free, no API key)

Ollama 0.40.18 serves the models locally on http://localhost:11434.

```powershell
winget install --id Ollama.Ollama --exact
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe scripts\smoke_test_llm.py
```

All components call the model through `aianalyst/llm.py` with temperature 0, seed 42,
an 8,192-token context and thinking mode off. Set `AIANALYST_MODEL` to switch models.

Use the `-instruct` tag: plain `qwen3:4b` is a thinking model that writes long reasoning
before every answer (315 vs 18 tokens on the same question in the smoke test).
On the development laptop (i5-1135G7, 8 GB RAM, CPU only) generation runs at about
4–5 tokens/s, so the full 1,000-run experiment runs on a free Kaggle GPU.

## Synthetic SME dataset

```powershell
.\.venv\Scripts\python.exe -m aianalyst.data.generate_synthetic --out data/synthetic --seed 42
.\.venv\Scripts\python.exe -m pytest -q
```

Writes `orders`, `order_lines`, `products`, `customers`, `stores`, `sales_reps` as CSV and
`data/synthetic/sme.duckdb`, plus `manifest.json` describing the planted effects E1–E8
and the SHA-256 of each CSV. The tests confirm every planted effect is present.

Business rule: revenue = quantity × unit_price over lines of orders with status `completed`.

## Online Retail II (real data)

Download `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip` (43.5 MB,
CC BY 4.0) into `data/raw/online_retail_ii/`, extract it, then:

```powershell
.\.venv\Scripts\python.exe -I -c "import sys, os; sys.path.insert(0, os.getcwd()); from aianalyst.data.load_online_retail import main; main()"
```

Loads both sheets into `data/online_retail/retail.duckdb` (table `transactions`) unchanged,
except the 22,523 rows duplicated across the two sheets for 1-9 Dec 2010, which are removed
after checking they are identical. Without that fix December 2010 revenue is inflated by 53%.

## Benchmark (100 questions: 60 synthetic + 40 Online Retail II, 30 traps)

```powershell
.\.venv\Scripts\python.exe -m aianalyst.benchmark.build_ground_truth --dataset synthetic
.\.venv\Scripts\python.exe -m aianalyst.benchmark.build_ground_truth --dataset retail
.\.venv\Scripts\python.exe -m aianalyst.benchmark.build_ground_truth --dataset retail --freeze
```

`benchmark/questions_<dataset>.yaml` holds the questions, reference SQL, expected verdicts
and gold answers. The builder writes `benchmark/ground_truth_<dataset>.json` and fails if a
query breaks, a significance test contradicts a verdict, or a trap condition is not met.
`--freeze` records hashes and a timestamp (once only); freeze before writing pipeline code.
Both benchmarks were frozen on 2026-11-26 (synthetic 19:45 UTC, retail 19:59 UTC); tests
fail if any frozen file changes or if recomputing the answers no longer reproduces them.

Online Retail II net revenue = quantity × price over product lines with cancellations as
negative amounts; postage, fees, manual adjustments, gift vouchers, bad-debt invoices and
zero-price stock adjustments are excluded (see `RETAIL_VIEWS` in the builder).

## Semantic layer

`config/semantic_<dataset>.yaml` defines, once, the raw-table descriptions, business rules,
governed views (rules applied), metrics and dimensions. `aianalyst/semantic.py` loads it and
opens every database connection read-only with file access disabled. Baselines see only the
table descriptions and business rules; the pipeline also uses the views and metrics.

## Running systems

```powershell
.\.venv\Scripts\python.exe -m aianalyst.run --system B1 --dataset synthetic
.\.venv\Scripts\python.exe -m aianalyst.run --system B0 --dataset retail --ids R001,R033
```

| System | What it does |
|---|---|
| B0 | Direct LLM: table descriptions, rules, summary stats and a 50-row sample of the raw export; answers in text |
| B1 | Text-to-SQL: writes free SQL on the raw tables (1 retry on error); DuckDB runs it; the LLM explains the result |
| A1 | Pipeline: planner (JSON plan) → executor (SQL templates) → narrator; no verifier |
| A2 | As A1, with the nine verifier rules given to the narrator as written instructions |
| P  | Full pipeline: planner → executor → statistical verifier (V2–V9) → narrator with number grounding (V1) |

Develop only on the pilot questions (`pilot/questions_pilot.yaml`, never the benchmark):

```powershell
.\.venv\Scripts\python.exe -m aianalyst.run --system P --dataset synthetic --pilot
```

Pipeline code is in `aianalyst/pipeline/` (plan, executor, verifier, grounding, narrator). The
verifier is tested on a synthetic dataset generated with seed 7, not the benchmark's seed 42.

Systems receive only the question text. Answers, SQL, result previews, token counts and
timings go to `runs/<dataset>/<system>__<model>.jsonl`; reruns skip questions already answered.

## Scoring and statistics

After the full run, put the downloaded `runs_full.zip` contents into `runs/` (`runs/synthetic/*.jsonl`,
`runs/retail/*.jsonl`), then:

```powershell
.\.venv\Scripts\python.exe -m aianalyst.scoring.auto            # automatic scores -> results/auto_scores.csv
.\.venv\Scripts\python.exe -m aianalyst.scoring.rubric make     # blinded sheets -> scoring/
# fill scoring/rating_sheet.xlsx (and give scoring/second_rater.xlsx to a second rater)
.\.venv\Scripts\python.exe scripts\align_second_rater.py          # second sheet came back shifted one column; writes second_rater_aligned.xlsx
.\.venv\Scripts\python.exe -m aianalyst.scoring.rubric kappa    # inter-rater agreement
.\.venv\Scripts\python.exe -m aianalyst.scoring.analyze         # results/summary.csv, hypotheses.csv, robustness.csv, report.md
.\.venv\Scripts\python.exe scripts\threshold_sensitivity.py      # verifier labels at alpha 0.01 / n 50 (slow)
```

- **Automatic (all 1,000 answers):** key figures within tolerance, invented numbers (M2), execution
  success (M5), time and tokens (M6), caveat keywords.
- **Rated by hand (non-factual questions only, 470 answers):** conclusion, reason, spurious trap
  claim, unneeded caveat. Rows are shuffled and blinded (system and model hidden; the key is in
  `scoring/rating_key.csv`). Keyword suggestions speed rating up; the second-rater sheet (20%) has none.
- `scoring/recheck_list.xlsx` holds the author's recheck of 29 contradictory trap rows. `analyze` lays it over
  `rating_sheet.xlsx` (never edited); results with the first marks are in `results/robustness.csv` and
  `results/before_recheck/`. Rater agreement uses the first marks.
- `analyze` works before rating is finished and reports how many answers are still unrated.

## Demonstration interface

Double-click `start_ui.bat`, or:

```powershell
.\.venv\Scripts\python.exe ui\app.py
```

It opens http://127.0.0.1:8765 in the browser. It looks like a shop's carbon-copy invoice book: the white copy is the
answer, yellow the checks, pink the five systems side by side, blue the plan and SQL. **Study results** draws the
figures of the study from `results/` and `scoring/`. **Saved answers** replay P's logged answers from `runs/` (instant, no
AI needed) next to the reference answer and the other four systems. **New questions** go through the frozen pipeline
on the local Ollama model (a few minutes on a laptop CPU) and are not written to `runs/`. It uses the Python standard
library only, listens on this computer only, works offline, and covers the two study datasets only.

Save all figures and screenshots for the thesis as PNG (about 300 dpi; uses the installed Edge or Chrome):

```powershell
.\.venv\Scripts\python.exe scripts\export_figures.py            # -> thesis/figures/ui/
.\.venv\Scripts\python.exe scripts\export_figures.py --id S050  # the four copies of one question
```

`scoring/error_groups_final.xlsx` holds the error analysis (thesis Section 5.5): P's 38 wrong answers (medium model), the AI-drafted group, the author's check and the final group.

## Layout

```
aianalyst/data/generate_synthetic.py   synthetic retailer with planted effects
aianalyst/benchmark/build_ground_truth.py  runs reference SQL, checks verdicts, freezes
aianalyst/llm.py                       local Ollama wrapper used by every component
aianalyst/semantic.py                  semantic layer loader + safe read-only connections
aianalyst/sqlexec.py                   guarded SQL execution (read-only, timeout, row cap)
aianalyst/systems/                     B0 direct LLM, B1 text-to-SQL, A1/A2/P pipeline systems
aianalyst/run.py                       benchmark runner (JSONL logs, resumable)
ui/app.py, ui/index.html               demonstration interface (outside the frozen system)
config/semantic_*.yaml                 semantic layer per dataset
benchmark/questions_*.yaml             100 benchmark questions (60 synthetic, 40 real; 30 traps)
tests/test_synthetic.py                one test per planted effect + reproducibility
tests/test_benchmark.py                benchmark builds cleanly, all traps covered
runs/                                  logged answers of all 1,000 runs (runs/_pilot: development only)
scoring/, results/                     hand ratings, rater agreement, statistics
system/FROZEN_system.json              hashes of the code and prompts frozen before the full run
kaggle/                                notebook that ran the experiment on a free GPU
thesis/figures/                        figures used in the thesis
data/synthetic/                        generated data (CSV/DuckDB ignored by git; manifest kept)
```

`scripts\freeze_system.py --check` confirms that the code still matches the frozen version.

## Data source

Online Retail II: Chen, D. (2019), UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D, CC BY 4.0.
The synthetic shop is generated by this project and describes no real business.
