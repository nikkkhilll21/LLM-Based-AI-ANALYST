"""Demonstration interface for the frozen AI analyst (methodology Section 3).

    .venv\\Scripts\\python.exe ui\\app.py        # opens http://127.0.0.1:8765

Three views:
  saved examples - replays the logged answers of the full run (no AI needed, instant)
  live question  - sends a new question through the frozen full pipeline (P) on a local Ollama model
  study results  - draws the figures of the study from results/ and scoring/

It only calls the frozen system; it contains no analysis logic of its own. Uses the Python standard
library alone, listens on this computer only, and never writes to runs/ or results/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import uuid
import webbrowser
from datetime import date, timedelta
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from aianalyst import llm, semantic  # noqa: E402
from aianalyst.pipeline.executor import MAX_GROUPS_REPORTED, execute  # noqa: E402
from aianalyst.pipeline.plan import TIME_GRAINS, AnalysisPlan  # noqa: E402
from aianalyst.run import output_path  # noqa: E402
from aianalyst.systems.pipeline_systems import FullPipeline  # noqa: E402

PAGE = Path(__file__).with_name("index.html")
SCORED = ROOT / "results" / "answers_scored.csv"
MODELS = {"qwen3:4b-instruct": "Small AI (4B)", "qwen3:8b": "Medium AI (8B)"}
SHOPS = {"synthetic": "Homeware shop", "retail": "Online gift shop"}
SYSTEMS = {
    "B0": ("Chatbot only", "Reads a sample of the data and guesses"),
    "B1": ("AI writes the SQL", "The usual text-to-SQL approach"),
    "A1": ("Our system, no checks", "Same calculations, nothing verified"),
    "A2": ("Our system, rules as text", "The nine rules written as instructions"),
    "P": ("Our full system", "Every claim checked in code"),
}
CHECKS = {
    "V2": "Enough orders", "V3": "Bigger than chance", "V4": "Unusual for this business", "V5": "Not just the season",
    "V6": "Not a product-mix effect", "V7": "Not one large order", "V8": "Data is complete", "V9": "Stands out in the ranking",
}
MAX_BARS = 12


# ------------------------------------------------------------------ plain wording
def nice_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def span(period: dict) -> str:
    """'2025' or 'Mar 2025' for a whole year or month, otherwise both dates."""
    a, b = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
    if a.day == 1 and (b + timedelta(days=1)).day == 1 and a.year == b.year:
        if (a.month, b.month) == (1, 12):
            return str(a.year)
        if a.month == b.month:
            return f"{a:%b %Y}"
    return f"{nice_date(period['start'])} to {nice_date(period['end'])}"


def plain(text: str) -> str:
    """Executor and verifier wording for a reader who does not know the field names."""
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", lambda m: _safe_date(m.group()), text)
    text = re.sub(r"^(\d{4})-(\d{2}):", lambda m: f"{date(int(m[1]), int(m[2]), 1):%b %Y}:", text)  # month groups
    return re.sub(r"\b[a-z]+(?:_[a-z]+)+\b", lambda m: m.group().replace("_", " "), text)


def _safe_date(iso: str) -> str:
    try:
        return nice_date(iso)
    except ValueError:
        return iso


def plan_steps(plan: dict | None) -> list[list[str]]:
    if not plan or "metric" not in plan:
        return []
    steps = [["Measure", plan["metric"].replace("_", " ")], ["Period", span(plan["period"])]]
    if plan.get("compare_to"):
        steps.append(["Compared with", span(plan["compare_to"])])
    if plan.get("breakdown"):
        by = plan["breakdown"].replace("_", " ")
        steps.append(["Split by", f"{by}: {plan['versus_rest']} against all others" if plan.get("versus_rest") else by])
    for f in plan.get("filters") or []:
        steps.append(["Only", f"{f['dimension'].replace('_', ' ')} = {', '.join(f['values'])}"])
    if plan.get("rank"):
        steps.append(["Looking for", "the highest" if plan["rank"] == "top" else "the lowest"])
    steps.append(["Type of question", "needs a judgement, so every statistical check that fits is run"
                  if plan["intent"] == "judgement" else "a plain fact, so only the data checks are run"])
    steps += [["Corrected by code", r] for r in plan.get("repairs") or []]
    return steps


def claims(verifier: list | None) -> list[dict]:
    out = []
    for v in verifier or []:
        checks = [{"id": c["id"], "name": CHECKS.get(c["id"], c["id"]), "status": c["status"], "detail": plain(c["detail"])}
                  for c in v["checks"]]
        out.append({"text": plain(v["fact"]), "label": v["label"], "checks": checks,
                    "reasons": [c["detail"] for c in checks if c["status"] == "fail" and c["detail"]],
                    "applied": sum(c["status"] != "na" for c in checks)})
    return out


# ------------------------------------------------------------------ chart data
def chart(dataset: str, plan: dict | None) -> dict | None:
    """Re-run the plan's calculation (database only, no AI) and return every group for the chart."""
    if not plan or "metric" not in plan:
        return None
    sl = semantic.load(dataset)
    if not sl.db_path.exists():  # data not built or downloaded yet: the saved answer still opens
        return None
    con = semantic.connect(dataset)
    try:
        ex = execute(con, sl, AnalysisPlan.model_validate(plan))
    except Exception:  # noqa: BLE001 - a missing chart must never hide the answer
        return None
    finally:
        con.close()
    t = ex.table
    cur = t[t["period"] == "current"].set_index("grp")["value"]
    prev = t[t["period"] == "previous"].set_index("grp")["value"] if plan.get("compare_to") else None
    names = [span(plan["period"])] + ([span(plan["compare_to"])] if prev is not None else [])
    unit, metric, grain = sl.metrics[plan["metric"]].unit, plan["metric"].replace("_", " "), plan.get("breakdown")
    num = lambda v: None if v is None or pd.isna(v) else float(v)  # noqa: E731
    if grain is None:
        if prev is None:
            return None  # a single figure needs no chart
        rows = [{"label": names[1], "value": num(prev.iloc[0]) if len(prev) else None},
                {"label": names[0], "value": num(cur.iloc[0])}]
        return {"kind": "bars", "metric": metric, "unit": unit, "series": ["Amount"], "rows": rows, "hidden": 0, "note": ""}
    is_time = grain in TIME_GRAINS
    if grain == "weekday":
        week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        order = [d for d in week if d in cur.index]
    else:
        order = sorted(cur.index) if is_time else list(cur.sort_values(ascending=plan.get("rank") == "bottom").index)
    if not is_time and prev is not None and plan.get("rank"):  # keep the groups the AI was shown
        order = [f.group for f in ex.facts if f.group in cur.index]
    shown = order if is_time else order[:MAX_BARS]
    rows = [{"label": str(g), "value": num(cur[g]), "previous": num(prev.get(g)) if prev is not None else None} for g in shown]
    note = ""
    if is_time and ex.n_groups > MAX_GROUPS_REPORTED:
        note = (f"The chart shows all {ex.n_groups} periods. The AI only received the first {MAX_GROUPS_REPORTED}, "
                "a known limit of the evaluated version, so its answer can miss the later ones.")
    return {"kind": "columns" if is_time else "bars", "metric": metric, "unit": unit, "series": names, "rows": rows,
            "hidden": len(order) - len(shown), "note": note}


# ------------------------------------------------------------------ saved examples
@lru_cache(maxsize=None)
def saved(dataset: str, system: str, model: str) -> dict[str, dict]:
    path = output_path(dataset, system, model)
    if not path.exists():
        return {}
    return {r["question_id"]: r for r in map(json.loads, filter(None, path.read_text(encoding="utf-8").splitlines()))}


@lru_cache(maxsize=None)
def answer_key(dataset: str) -> dict[str, dict]:
    raw = json.loads((ROOT / "benchmark" / f"ground_truth_{dataset}.json").read_text(encoding="utf-8"))["questions"]
    rows = raw.values() if isinstance(raw, dict) else raw
    return {q["id"]: {"category": q["category"], "gold": str(q["gold"]), "question": q["question"]} for q in rows}


@lru_cache(maxsize=None)
def marks() -> dict[tuple, bool]:
    if not SCORED.exists():
        return {}
    d = pd.read_csv(SCORED, usecols=["dataset", "question_id", "system", "model", "m1_correct"]).dropna()
    return {(r.dataset, r.question_id, r.system, r.model): bool(r.m1_correct) for r in d.itertuples()}


def present(dataset: str, rec: dict) -> dict:
    """One logged or fresh answer, in the shape the page draws."""
    return {"question": rec["question"], "answer": rec["answer"] or "The system could not answer this question.",
            "error": rec.get("error"), "claims": claims(rec.get("verifier")), "plan": plan_steps(rec.get("plan")),
            "sql": rec.get("sql") or "", "chart": chart(dataset, rec.get("plan")), "seconds": rec.get("seconds"),
            "model": MODELS.get(rec["model"], rec["model"])}


def example(dataset: str, qid: str, model: str) -> dict:
    rec = saved(dataset, "P", model)[qid]
    key, m = answer_key(dataset)[qid], marks()
    others = [{"system": s, "name": n, "what": w, "answer": saved(dataset, s, model)[qid]["answer"] or "No answer.",
               "correct": m.get((dataset, qid, s, model))}
              for s, (n, w) in SYSTEMS.items() if qid in saved(dataset, s, model)]
    return {**present(dataset, rec), "id": qid, "gold": key["gold"], "category": key["category"], "others": others,
            "correct": m.get((dataset, qid, "P", model))}


def meta() -> dict:
    shops = []
    for ds, name in SHOPS.items():
        logged = set(saved(ds, "P", "qwen3:4b-instruct")) | set(saved(ds, "P", "qwen3:8b"))
        shops.append({"id": ds, "name": name, "about": " ".join(semantic.load(ds).description.split()),
                      "questions": [{"id": q, "text": k["question"], "category": k["category"]}
                                    for q, k in answer_key(ds).items() if q in logged]})
    return {"shops": shops, "models": [{"id": i, "name": n} for i, n in MODELS.items()], "live": live_models()}


def live_models() -> list[dict]:
    """Models Ollama can run now; empty when Ollama is not running."""
    try:
        import ollama
        return [{"id": m.model, "name": MODELS[m.model]} for m in ollama.Client(timeout=3).list().models if m.model in MODELS]
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ results of the study
@lru_cache(maxsize=None)
def results() -> dict:
    """The study's result tables, read from results/ and scoring/; nothing is recalculated here."""
    num = lambda v: None if pd.isna(v) else round(float(v), 4)  # noqa: E731
    ci = lambda v: [float(x) for x in str(v).split(" to ")] if isinstance(v, str) else None  # noqa: E731
    summ = pd.read_csv(ROOT / "results" / "summary.csv")
    rates = [{"system": r.system, "model": r.model, "accuracy": num(r.m1_correct), "accuracy_ci": ci(r.m1_correct_ci),
              "traps": num(r.m3_spurious), "traps_ci": ci(r.m3_spurious_ci), "alarms": num(r.m4_false_alarm)}
             for r in summ.itertuples()]
    hyp = pd.read_csv(ROOT / "results" / "hypotheses.csv")
    tests = [{"id": r.hypothesis, "outcome": r.outcome, "a": r.a, "b": r.b, "diff": num(r.diff_a_minus_b),
              "ci": ci(r.diff_ci95), "p": num(r.p), "p_holm": num(r.p_holm)} for r in hyp.itertuples()]
    d = pd.read_csv(SCORED, usecols=["question_id", "dataset", "system", "model", "category", "m1_correct", "m3_spurious"])
    order = {c: i for i, c in enumerate(["lookup", "comparison", "trend", "diagnostic", "trap"])}
    qs = d.drop_duplicates("question_id")
    qs = qs.assign(o=qs["category"].map(order)).sort_values(["o", "question_id"])
    questions = [{"id": r.question_id, "shop": r.dataset, "category": r.category,
                  "text": answer_key(r.dataset)[r.question_id]["question"]} for r in qs.itertuples()]
    grid = {m: {s: {"correct": [num(v) for v in g["m1_correct"]], "fell": [num(v) for v in g["m3_spurious"]]}
                for s in SYSTEMS
                for g in [d[(d.model == m) & (d.system == s)].set_index("question_id").reindex(qs["question_id"])]}
            for m in MODELS}
    path, errors = ROOT / "scoring" / "error_groups_final.xlsx", []
    if path.exists():
        n = pd.read_excel(path, sheet_name=0, dtype=str)["Final group"].value_counts()
        errors = [{"group": g, "n": int(v)} for g, v in n.items()]
    return {"rates": rates, "tests": tests, "questions": questions, "grid": grid, "errors": errors,
            "systems": [{"id": s, "name": n, "what": w} for s, (n, w) in SYSTEMS.items()]}


# ------------------------------------------------------------------ live questions
JOBS: dict[str, dict] = {}
BUSY = threading.Lock()  # one question at a time: a laptop cannot run two


def run_job(job: dict, dataset: str, question: str, model: str, chat_fn=None, structured_fn=None) -> None:
    """Run the frozen pipeline; wrapping the two model calls shows which stage it has reached."""
    chat_fn, structured_fn = chat_fn or llm.chat, structured_fn or llm.chat_structured

    def structured(*a, **k):
        job["stage"] = "plan"
        res = structured_fn(*a, **k)
        job["stage"] = "check"
        return res

    def chat(*a, **k):
        job["stage"] = "write"
        return chat_fn(*a, **k)

    try:
        ans = FullPipeline(dataset, model=model, chat_fn=chat, structured_fn=structured).answer("LIVE", question).to_dict()
        if ans["error"] and not ans["plan"]:
            job["failed"] = "The local AI model did not respond. Check that Ollama is running, then try again."
        else:
            job["result"] = present(dataset, ans)
    except Exception as e:  # noqa: BLE001
        job["failed"] = f"Something went wrong: {e}"
    finally:
        job["done"] = True
        BUSY.release()


def ask(body: dict) -> tuple[int, dict]:
    question, dataset, model = str(body.get("question", "")).strip(), body.get("dataset"), body.get("model")
    if not question or len(question) > 400 or dataset not in SHOPS or model not in MODELS:
        return 400, {"error": "Type a question of up to 400 characters."}
    if not semantic.load(dataset).db_path.exists():
        return 400, {"error": "This shop's data is not on this computer yet. The README explains how to add it."}
    if not BUSY.acquire(blocking=False):
        return 409, {"error": "The AI is still working on the previous question."}
    jid = uuid.uuid4().hex
    JOBS.clear()
    job = JOBS[jid] = {"stage": "plan", "done": False}
    threading.Thread(target=run_job, args=(job, dataset, question, model), daemon=True).start()
    return 202, {"job": jid}


# ------------------------------------------------------------------ web server
class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, default=str).encode(), "application/json; charset=utf-8")

    def _local(self) -> bool:
        """Refuse requests another website could send to this address."""
        return (self.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self) -> None:  # noqa: N802
        if not self._local():
            return self._json(403, {"error": "local use only"})
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/meta":
                return self._json(200, meta())
            if url.path == "/api/results":
                return self._json(200, results())
            if url.path == "/api/example":
                return self._json(200, example(q["dataset"], q["id"], q["model"]))
            if url.path == "/api/job" and q.get("id") in JOBS:
                return self._json(200, JOBS[q["id"]])
        except KeyError:
            pass
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._local() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._json(403, {"error": "local use only"})
        if self.path != "/api/ask":
            return self._json(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 10_000)))
        except ValueError:
            return self._json(400, {"error": "bad request"})
        self._json(*ask(body if isinstance(body, dict) else {}))

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Demonstration interface")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"AI analyst is open at {url}  (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
