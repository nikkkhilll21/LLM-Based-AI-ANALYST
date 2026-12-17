"""B1 - Text-to-SQL agent: the standard approach in the literature.

The model writes free SQL against the raw tables (given their descriptions and the business
rules), DuckDB runs it, one retry is allowed on error, and the model explains the result.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel

from aianalyst import semantic
from aianalyst.sqlexec import result_to_text, run_query
from aianalyst.systems.base import Answer, System

SQL_PROMPT = (
    "You are a data analyst writing DuckDB SQL for a small business. Write ONE read-only "
    "SELECT query that answers the question. Use only the tables and columns listed, and "
    "apply the business rules exactly. Return JSON of the form {\"sql\": \"...\"}."
)
EXPLAIN_PROMPT = (
    "You are a business analyst explaining a query result to a small-business owner. Answer "
    "their question in plain English in at most 120 words, using the numbers in the result. "
    "Do not invent numbers that are not in the result. All money amounts are in {currency}."
)
MAX_ATTEMPTS = 2  # first try + one retry with the error message


class SQLOutput(BaseModel):
    sql: str


def currency_name(dataset: str) -> str:
    code = semantic.load(dataset).currency
    return {"GBP": "GBP (£)", "EUR": "EUR (€)", "USD": "USD ($)"}.get(code, code)


@lru_cache(maxsize=None)
def database_context(dataset: str) -> str:
    sl = semantic.load(dataset)
    con = semantic.connect(dataset, with_views=False)
    text = (f"About the business: {sl.description.strip()}\n\n"
            f"Database (DuckDB):\n{semantic.schema_text(con, sl)}\n\n"
            f"Business rules:\n{semantic.rules_text(sl)}")
    con.close()
    return text


class TextToSQL(System):
    name = "B1"

    def _answer(self, ans: Answer) -> None:
        messages = [
            {"role": "system", "content": SQL_PROMPT},
            {"role": "user", "content": f"{database_context(self.dataset)}\n\nQuestion: {ans.question}"},
        ]
        con = semantic.connect(self.dataset, with_views=False)
        try:
            result = None
            for attempt in range(1, MAX_ATTEMPTS + 1):
                out, res = self.structured(messages, SQLOutput, model=self.model)
                ans.record(res, f"sql_attempt_{attempt}")
                ans.sql = out.sql
                result = run_query(con, out.sql)
                if result.ok:
                    break
                messages = messages + [
                    {"role": "assistant", "content": out.model_dump_json()},
                    {"role": "user", "content": f"That query failed: {result.error}\nReturn a corrected query."},
                ]
        finally:
            con.close()

        if not result.ok:
            ans.error = f"SQL failed after {MAX_ATTEMPTS} attempts: {result.error}"
            ans.answer = "I could not compute an answer to this question from the data."
            return

        ans.result_preview = result_to_text(result.df)
        res = self.chat([
            {"role": "system", "content": EXPLAIN_PROMPT.format(currency=currency_name(self.dataset))},
            {"role": "user", "content": (f"Question: {ans.question}\n\nSQL used:\n{ans.sql}\n\n"
                                         f"Query result ({len(result.df)} rows):\n{ans.result_preview}")},
        ], model=self.model)
        ans.record(res, "explain")
        ans.answer = res.text.strip()
