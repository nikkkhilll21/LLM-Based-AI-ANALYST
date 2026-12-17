"""Freeze the system under test (methodology 7.3, step 2), as the benchmark was frozen.

Records SHA-256 hashes of every file that can change an answer: the code, the semantic layer
(which holds the business rules and planner examples), the requirements and the model tags.

    python scripts/freeze_system.py           # write system/FROZEN_system.json (once only)
    python scripts/freeze_system.py --check   # compare the current files with the freeze record
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "system" / "FROZEN_system.json"
MODELS = ["qwen3:4b-instruct", "qwen3:8b"]
OLLAMA_VERSION = "0.40.18"


NOT_SYSTEM = {"__pycache__", "scoring"}  # scoring runs after the answers exist and cannot change them


def system_files() -> list[Path]:
    files = sorted(p for p in (ROOT / "aianalyst").rglob("*.py") if not NOT_SYSTEM & set(p.parts))
    return files + sorted((ROOT / "config").glob("*.yaml")) + [ROOT / "requirements.txt"]


def fingerprint() -> dict:
    # Normalise line endings so the same code hashes the same on Windows and on Kaggle's Linux.
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in system_files()}


def check() -> list[str]:
    """Differences between the current files and the freeze record (empty = unchanged)."""
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    now = fingerprint()
    diffs = [f"changed: {f}" for f in now if f in frozen["files"] and now[f] != frozen["files"][f]]
    diffs += [f"added: {f}" for f in now if f not in frozen["files"]]
    diffs += [f"removed: {f}" for f in frozen["files"] if f not in now]
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        if not FREEZE.exists():
            sys.exit("system not frozen yet")
        diffs = check()
        print("\n".join(diffs) if diffs else "system matches the freeze record")
        sys.exit(1 if diffs else 0)
    if FREEZE.exists():
        sys.exit(f"{FREEZE.relative_to(ROOT)} already exists; a frozen system is not re-frozen.")
    FREEZE.parent.mkdir(exist_ok=True)
    FREEZE.write_text(json.dumps({
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": MODELS, "ollama_version": OLLAMA_VERSION,
        "settings": {"temperature": 0, "seed": 42, "num_ctx": 8192, "think": False},
        "files": fingerprint(),
    }, indent=2), encoding="utf-8")
    print(f"frozen {len(system_files())} files -> {FREEZE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
