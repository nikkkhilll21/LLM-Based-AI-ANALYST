"""The demonstration interface: every saved answer opens, and live questions go through the frozen pipeline."""
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from aianalyst.llm import LLMResult

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ui_app", ROOT / "ui" / "app.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)

pytestmark = pytest.mark.skipif(not ui.saved("synthetic", "P", "qwen3:8b"), reason="run logs not present")


@pytest.mark.parametrize("dataset", ["synthetic", "retail"])
def test_every_saved_answer_opens(dataset):
    for model in ui.MODELS:
        for qid in ui.saved(dataset, "P", model):
            r = ui.example(dataset, qid, model)
            json.dumps(r)
            assert r["answer"] and len(r["others"]) == 5 and r["gold"]
            if r["plan"] and not r["error"]:
                assert r["claims"]
            if r["chart"]:
                assert r["chart"]["rows"] and all(row["label"] for row in r["chart"]["rows"])


@pytest.mark.skipif(not ui.semantic.load("synthetic").db_path.exists(), reason="synthetic DB missing")
def test_chart_shows_the_months_the_executor_cut_off():
    c = ui.example("synthetic", "S024", "qwen3:8b")["chart"]
    assert len(c["rows"]) == 12 and max(c["rows"], key=lambda r: r["value"])["label"] == "2024-12"
    assert "first 10" in c["note"]


def test_wording_is_plain():
    assert ui.plain("average_order_value £5 (2025-03-01 to 2025-03-31)") == "average order value £5 (1 Mar 2025 to 31 Mar 2025)"


def test_whole_years_and_months_get_short_names():
    assert ui.span({"start": "2025-01-01", "end": "2025-12-31"}) == "2025"
    assert ui.span({"start": "2025-02-01", "end": "2025-02-28"}) == "Feb 2025"
    assert ui.span({"start": "2025-04-01", "end": "2025-06-30"}) == "1 Apr 2025 to 30 Jun 2025"


def fake_llm():
    plan = {"intent": "fact", "metric": "revenue", "period": {"start": "2025-01-01", "end": "2025-12-31"}}
    res = lambda t: LLMResult(t, "fake", 1, 1, 0.0)  # noqa: E731
    return (lambda messages, model=None, **k: res("Revenue was £3,952,177.50.")), \
           (lambda messages, schema, model=None, **k: (schema.model_validate(plan), res(json.dumps(plan))))


def test_live_question_uses_the_full_pipeline():
    chat, structured = fake_llm()
    job = {"stage": "plan", "done": False}
    ui.BUSY.acquire()
    ui.run_job(job, "synthetic", "What was our total revenue in 2025?", "qwen3:4b-instruct", chat, structured)
    assert job["done"] and job["stage"] == "write" and not ui.BUSY.locked()
    assert job["result"]["claims"][0]["label"] == "supported" and "3,952,177.50" in job["result"]["answer"]


def test_server_is_local_only_and_validates_input():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def status(path, data=None, headers=None):
        try:
            return urllib.request.urlopen(urllib.request.Request(base + path, data, headers or {})).status
        except urllib.error.HTTPError as e:
            return e.code
    try:
        assert status("/") == 200
        assert status("/", headers={"Host": "evil.example"}) == 403
        assert status("/api/example?dataset=synthetic&id=NOPE&model=qwen3:8b") == 404
        js = {"Content-Type": "application/json"}
        assert status("/api/ask", b'{"question":""}', js) == 400
        assert status("/api/ask", b'{"question":"x"}', {"Content-Type": "text/plain"}) == 403
    finally:
        srv.shutdown()


def test_study_results_match_the_published_numbers():
    r = ui.results()
    json.dumps(r)
    p8 = next(x for x in r["rates"] if x["system"] == "P" and x["model"] == "qwen3:8b")
    assert p8["accuracy"] == 0.62 and len(r["questions"]) == 100 and len(r["tests"]) == 11
    grid = r["grid"]["qwen3:8b"]
    assert sum(grid["P"]["correct"]) == 62
    fell = {s: [v for v in grid[s]["fell"] if v is not None] for s in ("A1", "P")}
    assert len(fell["P"]) == 29 and sum(fell["P"]) == 8 and sum(fell["A1"]) == 18
    assert min(t["p_holm"] for t in r["tests"]) > 0.05  # no planned test survives the correction
    assert sum(e["n"] for e in r["errors"]) == 38
