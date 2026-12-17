"""B0 - Direct LLM: the "paste your data into a chatbot" approach.

The model sees the table descriptions, business rules, summary statistics of a raw data
export and a 50-row sample, then answers in text. It cannot run any computation.
"""
from __future__ import annotations

from functools import lru_cache

from aianalyst import semantic
from aianalyst.sqlexec import result_to_text
from aianalyst.systems.base import Answer, System
from aianalyst.systems.b1_text_to_sql import currency_name

SYSTEM_PROMPT = (
    "You are a business analyst for a small company. Answer the owner's question using only "
    "the information provided about their data. Be concise (at most 120 words) and state "
    "figures with units. All money amounts are in {currency}."
)


@lru_cache(maxsize=None)
def data_context(dataset: str, sample_rows: int = 50) -> str:
    """Business context + summary statistics + a fixed random sample of the raw export."""
    sl = semantic.load(dataset)
    con = semantic.connect(dataset, with_views=False)
    con.execute(f"CREATE TEMP VIEW export AS {sl.export_sql}")
    n = con.execute("SELECT count(*) FROM export").fetchone()[0]
    stats = [f"Data export: {n:,} rows."]
    for col, ctype, *_ in con.execute("DESCRIBE export").fetchall():
        q = f'"{col}"'
        if ctype in ("DATE", "TIMESTAMP") or ctype.startswith("TIMESTAMP"):
            lo, hi = con.execute(f"SELECT min({q}), max({q}) FROM export").fetchone()
            stats.append(f"- {col} ({ctype}): from {lo} to {hi}")
        elif ctype in ("BIGINT", "INTEGER", "DOUBLE", "DECIMAL", "FLOAT", "HUGEINT") or ctype.startswith("DECIMAL"):
            lo, hi, mean = con.execute(f"SELECT min({q}), max({q}), avg({q}) FROM export").fetchone()
            stats.append(f"- {col} ({ctype}): min {lo}, max {hi}, mean {mean:.2f}")
        else:
            k, nulls = con.execute(f"SELECT count(DISTINCT {q}), count(*) - count({q}) FROM export").fetchone()
            top = con.execute(f"SELECT {q}, count(*) FROM export GROUP BY 1 ORDER BY 2 DESC LIMIT 6").fetchall()
            top_txt = ", ".join(f"{v} ({c:,})" for v, c in top)
            stats.append(f"- {col} (text): {k:,} distinct, {nulls:,} missing; most common: {top_txt}")
    sample = con.execute(
        f"SELECT * FROM export USING SAMPLE reservoir({sample_rows} ROWS) REPEATABLE (42)").df()
    con.close()
    return (
        f"About the business: {sl.description.strip()}\n\n"
        f"Tables:\n" + "\n".join(f"- {t}: {d.strip()}" for t, d in sl.tables.items()) + "\n\n"
        f"Business rules:\n{semantic.rules_text(sl)}\n\n"
        f"Summary statistics of the raw export:\n" + "\n".join(stats) + "\n\n"
        f"Random sample of {sample_rows} export rows:\n{result_to_text(sample, sample_rows)}"
    )


class DirectLLM(System):
    name = "B0"

    def _answer(self, ans: Answer) -> None:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(currency=currency_name(self.dataset))},
            {"role": "user", "content": f"{data_context(self.dataset)}\n\nQuestion: {ans.question}"},
        ]
        res = self.chat(messages, model=self.model)
        ans.record(res, "answer")
        ans.answer = res.text.strip()
