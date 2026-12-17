"""Systems, semantic layer and SQL safety, tested with a fake LLM (no Ollama needed)."""
import json

import pytest

from aianalyst import semantic
from aianalyst.llm import LLMResult
from aianalyst.run import load_questions
from aianalyst.sqlexec import check_sql, clean_sql, run_query
from aianalyst.systems.b0_direct import DirectLLM, data_context
from aianalyst.systems.b1_text_to_sql import SQLOutput, TextToSQL


def _have(dataset):
    if not semantic.load(dataset).db_path.exists():
        pytest.skip(f"{dataset} DB missing")


def fake_result(text="ok"):
    return LLMResult(text=text, model="fake", prompt_tokens=10, output_tokens=5, seconds=0.01)


# ---------------------------------------------------------------- semantic layer
@pytest.mark.parametrize("dataset,metric,where,expected", [
    ("synthetic", "revenue", "year(order_date) = 2025", 3952177.5),       # = frozen S001
    ("synthetic", "average_order_value", "year(order_date) = 2024", 153.68),  # = frozen S003
    ("retail", "revenue", "year(day) = 2010", 9167334.85),                # = frozen R001
    ("retail", "order_count", "day BETWEEN '2011-11-01' AND '2011-11-30'", 2751),  # = frozen R002
])
def test_metrics_reproduce_frozen_answers(dataset, metric, where, expected):
    _have(dataset)
    m = semantic.load(dataset).metrics[metric]
    con = semantic.connect(dataset)
    got = con.execute(f"SELECT round({m.sql}, 2) FROM {m.view} WHERE {where}").fetchone()[0]
    assert got == pytest.approx(expected)


# ---------------------------------------------------------------- SQL safety
@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT 1; DROP TABLE orders",
                                 "WITH x AS (SELECT 1) DELETE FROM orders", "ATTACH 'x.db'", ""])
def test_unsafe_sql_rejected(sql):
    assert check_sql(clean_sql(sql)) is not None


def test_json_escaped_newlines_become_whitespace():
    sql = clean_sql("SELECT \\n    1 AS x \\nFROM range(1)")
    assert "\\" not in sql and check_sql(sql) is None
    _have("synthetic")
    assert run_query(semantic.connect("synthetic"), "SELECT \\n 1 AS x").ok


def test_safe_sql_allowed_even_with_keyword_in_string():
    assert check_sql(clean_sql("```sql\nSELECT 'delete me' AS note;\n```")) is None


def test_file_access_blocked():
    _have("synthetic")
    res = run_query(semantic.connect("synthetic"), "SELECT * FROM read_csv('requirements.txt')")
    assert not res.ok and "disabled" in res.error


# ---------------------------------------------------------------- B0
def test_b0_prompt_contains_context_and_question():
    _have("synthetic")
    seen = {}

    def chat(messages, model=None):
        seen["prompt"] = messages[-1]["content"]
        return fake_result("Revenue was about £4m.")

    ans = DirectLLM("synthetic", chat_fn=chat).answer("S001", "What was our total revenue in 2025?")
    assert ans.error is None and ans.answer == "Revenue was about £4m."
    assert "Random sample of 50 export rows" in seen["prompt"]
    assert seen["prompt"].endswith("Question: What was our total revenue in 2025?")
    assert len(ans.llm_calls) == 1


def test_b0_context_is_deterministic():
    _have("retail")
    data_context.cache_clear()
    a = data_context("retail")
    data_context.cache_clear()
    assert data_context("retail") == a


# ---------------------------------------------------------------- B1
def test_b1_runs_sql_and_explains():
    _have("synthetic")
    sql = ("SELECT round(sum(l.quantity * l.unit_price), 2) AS revenue FROM orders o "
           "JOIN order_lines l USING (order_id) WHERE o.status = 'completed' AND year(o.order_date) = 2025")

    def structured(messages, schema, model=None):
        return SQLOutput(sql=sql), fake_result(json.dumps({"sql": sql}))

    def chat(messages, model=None):
        assert "3952177.5" in messages[-1]["content"]
        return fake_result("Revenue in 2025 was £3,952,177.50.")

    ans = TextToSQL("synthetic", chat_fn=chat, structured_fn=structured).answer("S001", "Revenue 2025?")
    assert ans.error is None and ans.sql == sql
    assert "3952177.5" in ans.result_preview
    assert [c["step"] for c in ans.llm_calls] == ["sql_attempt_1", "explain"]


def test_b1_retries_once_then_gives_up():
    _have("synthetic")
    calls = []

    def structured(messages, schema, model=None):
        calls.append(messages)
        return SQLOutput(sql="SELECT no_such_column FROM orders"), fake_result()

    ans = TextToSQL("synthetic", structured_fn=structured, chat_fn=None).answer("S001", "Revenue 2025?")
    assert len(calls) == 2 and "failed" in calls[1][-1]["content"]
    assert ans.error.startswith("SQL failed after 2 attempts")


def test_runner_passes_only_question_text():
    for dataset in ("synthetic", "retail"):
        for qid, text in load_questions(dataset):
            assert isinstance(qid, str) and isinstance(text, str) and "SELECT" not in text
