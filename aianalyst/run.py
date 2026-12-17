"""Run a system over the benchmark and log every answer to JSONL.

Systems receive ONLY the question text - never the reference SQL, verdict or gold answer.
Runs resume: questions already answered in the output file are skipped.

    python -m aianalyst.run --system B1 --dataset synthetic
    python -m aianalyst.run --system B0 --dataset retail --ids R001,R033 --model qwen3:4b-instruct
    python -m aianalyst.run --system P --dataset synthetic --pilot      # development: pilot questions
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from aianalyst.llm import DEFAULT_MODEL
from aianalyst.systems.b0_direct import DirectLLM
from aianalyst.systems.b1_text_to_sql import TextToSQL
from aianalyst.systems.pipeline_systems import FullPipeline, PipelineNoVerifier, PipelineRulesAsInstructions

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"B0": DirectLLM, "B1": TextToSQL, "A1": PipelineNoVerifier,
           "A2": PipelineRulesAsInstructions, "P": FullPipeline}


def load_questions(dataset: str, pilot: bool = False) -> list[tuple[str, str]]:
    """(id, question text) only - nothing else from the question file leaves this function."""
    if pilot:
        raw = yaml.safe_load((ROOT / "pilot" / "questions_pilot.yaml").read_text(encoding="utf-8"))
        return [(q["id"], q["question"]) for q in raw if q["dataset"] == dataset]
    raw = yaml.safe_load((ROOT / "benchmark" / f"questions_{dataset}.yaml").read_text(encoding="utf-8"))
    return [(q["id"], q["question"]) for q in raw]


def output_path(dataset: str, system: str, model: str, pilot: bool = False) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    base = ROOT / "runs" / "_pilot" if pilot else ROOT / "runs"
    return base / dataset / f"{system}__{safe_model}.jsonl"


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["question_id"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a system over the benchmark.")
    ap.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    ap.add_argument("--dataset", choices=["synthetic", "retail"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ids", help="comma-separated question ids (default: all)")
    ap.add_argument("--limit", type=int, help="stop after this many new answers")
    ap.add_argument("--pilot", action="store_true", help="use the pilot questions (development only)")
    args = ap.parse_args()

    questions = load_questions(args.dataset, args.pilot)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q[0] in wanted]
    out = output_path(args.dataset, args.system, args.model, args.pilot)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [q for q in questions if q[0] not in skip][: args.limit]
    print(f"{args.system} on {args.dataset} with {args.model}: {len(todo)} to run, {len(skip)} already done -> {out.relative_to(ROOT)}")

    system = SYSTEMS[args.system](args.dataset, model=args.model)
    for i, (qid, text) in enumerate(todo, 1):
        ans = system.answer(qid, text)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ans.to_dict(), default=str) + "\n")
        status = "ERROR " + ans.error if ans.error else ans.answer[:90].replace("\n", " ")
        print(f"[{i}/{len(todo)}] {qid} {ans.seconds:.0f}s | {status}", flush=True)


if __name__ == "__main__":
    main()
