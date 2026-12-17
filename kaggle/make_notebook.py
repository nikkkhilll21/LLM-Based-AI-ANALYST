"""Writes kaggle/aianalyst_runner.ipynb (run once; the notebook is what gets uploaded)."""
import json
from pathlib import Path

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}  # noqa: E731
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                  "source": s.strip("\n").splitlines(keepends=True)}

cells = [
    md("""
# AI Analyst for SMEs - experiment runner

**Settings (right-hand panel):** Accelerator = *GPU T4 x2*, Internet = *On*, and add the
project dataset (the uploaded `aianalyst_bundle.zip`) under *Input*.

1. Run with `MODE = "pilot"` first (10 pilot questions, about 15 minutes).
2. Once the pilot answers look right and the system is frozen, set `MODE = "full"` and use
   **Save Version -> Save & Run All**, so the 1,000 runs continue in the background (up to 12 hours).
   Runs resume: re-running skips questions already answered in `runs/`.
3. Download `runs_<mode>.zip` from the *Output* tab.
"""),
    code("""
MODE = "pilot"        # "pilot" = 10 pilot questions; "full" = the 100 frozen benchmark questions
MODELS = ["qwen3:4b-instruct", "qwen3:8b"]
SYSTEMS = ["B0", "B1", "A1", "A2", "P"]
DATASETS = ["synthetic", "retail"]
OLLAMA_VERSION = "0.40.18"
"""),
    md("## 1. Copy the project into the working folder"),
    code("""
import glob, os, shutil, sys, time, urllib.request, zipfile
WORK, KEEP = "/kaggle/working/project", "/kaggle/working/_runs_backup"
os.chdir("/kaggle/working")
if os.path.exists(f"{WORK}/runs"):            # keep earlier answers so a full run can resume
    shutil.rmtree(KEEP, ignore_errors=True); shutil.move(f"{WORK}/runs", KEEP)
shutil.rmtree(WORK, ignore_errors=True)       # always start from the newest uploaded code
found = [p for p in glob.glob("/kaggle/input/**/aianalyst", recursive=True) if os.path.isdir(p)]
zips = glob.glob("/kaggle/input/**/aianalyst_bundle*.zip", recursive=True)
if found:                      # Kaggle extracted the zip on upload
    shutil.copytree(os.path.dirname(found[0]), WORK)
elif zips:                     # Kaggle kept the zip as-is
    zipfile.ZipFile(zips[0]).extractall(WORK)
else:
    raise SystemExit("Add the project dataset (aianalyst_bundle.zip) to this notebook under Input.")
if os.path.exists(KEEP):
    shutil.move(KEEP, f"{WORK}/runs")
os.chdir(WORK)
print(sorted(os.listdir()))
"""),
    md("## 2. Python packages (same pinned versions as on the laptop)"),
    code("!pip install -q -r requirements.txt && python -c \"import duckdb, ollama; print('duckdb', duckdb.__version__)\""),
    md("## 3. GPU and Ollama"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!apt-get -qq install -y zstd > /dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh > /dev/null
!ollama --version
"""),
    code("""
import subprocess
server = subprocess.Popen(["ollama", "serve"], stdout=open("/kaggle/working/ollama.log", "w"),
                          stderr=subprocess.STDOUT, env={**os.environ, "OLLAMA_KEEP_ALIVE": "30m"})
for _ in range(60):
    try:
        print(urllib.request.urlopen("http://localhost:11434/api/version").read().decode()); break
    except Exception:
        time.sleep(1)
"""),
    code("""
for m in MODELS:
    !ollama pull {m} > /dev/null && echo "pulled {m}"
!ollama list
"""),
    md("## 4. Check the environment: tests (simulated model) and a real-model smoke test"),
    code("""
!python -m pytest -q -p no:cacheprovider 2>&1 | tail -n 3
for m in MODELS:
    !python scripts/smoke_test_llm.py {m}
"""),
    md("## 5. Run every system on every dataset with every model"),
    code("""
flag = "--pilot" if MODE == "pilot" else ""
if MODE == "pilot":
    shutil.rmtree("runs/_pilot", ignore_errors=True)   # a pilot always starts fresh
else:  # the full run must use exactly the frozen system
    check = !python scripts/freeze_system.py --check
    print("\\n".join(check))
    assert check and check[-1] == "system matches the freeze record", "Code differs from the frozen system - stop."
start = time.time()
for model in MODELS:
    for ds in DATASETS:
        for system in SYSTEMS:
            print(f"\\n=== {system} | {ds} | {model} | {(time.time() - start) / 60:.0f} min so far", flush=True)
            !python -m aianalyst.run --system {system} --dataset {ds} --model {model} {flag}
print(f"\\nAll done in {(time.time() - start) / 60:.0f} minutes")
"""),
    md("## 6. Package the answers for download"),
    code("""
src = "runs/_pilot" if MODE == "pilot" else "runs"
shutil.make_archive(f"/kaggle/working/runs_{MODE}", "zip", src)
!find {src} -name "*.jsonl" -exec wc -l {} +
print(f"Download /kaggle/working/runs_{MODE}.zip from the Output tab.")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("aianalyst_runner.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
