"""Builds kaggle/aianalyst_bundle.zip: code, configs, frozen benchmark, pilot questions and the
two DuckDB databases. Leaves out the virtual environment, raw downloads, CSVs and past runs.

    python kaggle/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "aianalyst_bundle.zip"

INCLUDE_DIRS = ["aianalyst", "benchmark", "config", "pilot", "scripts", "tests"]
OPTIONAL_FILES = ["system/FROZEN_system.json"]  # present once the system is frozen
INCLUDE_FILES = [
    "requirements.txt", "pyproject.toml", "README.md",
    "data/synthetic/sme.duckdb", "data/synthetic/manifest.json",
    "data/online_retail/retail.duckdb", "data/online_retail/manifest.json",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def main() -> None:
    files = [ROOT / f for f in INCLUDE_FILES] + [ROOT / f for f in OPTIONAL_FILES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and not SKIP_PARTS & set(p.parts)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    OUT.unlink(missing_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f"{OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
