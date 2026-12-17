"""Run model-written SQL safely: one read-only query, a time limit, a row cap.

The connection itself is already read-only with external access disabled (semantic.connect);
the keyword check here is a second line of defence and gives the model a clear error.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import duckdb
import pandas as pd

FORBIDDEN = re.compile(
    r"\b(ATTACH|DETACH|COPY|INSTALL|LOAD|PRAGMA|SET|RESET|CREATE|INSERT|UPDATE|DELETE|DROP|ALTER|"
    r"EXPORT|IMPORT|CALL|CHECKPOINT|VACUUM|USE)\b",
    re.IGNORECASE,
)


@dataclass
class QueryResult:
    df: pd.DataFrame | None
    error: str | None
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def clean_sql(sql: str) -> str:
    """Strip markdown fences, comments and a trailing semicolon.

    Models writing SQL inside JSON sometimes double-escape whitespace, leaving the two
    characters backslash-n in the query. That is a formatting artefact, not an analysis
    error, so it is turned back into real whitespace (for every system alike).
    """
    sql = sql.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", " ")
    sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.IGNORECASE | re.MULTILINE)
    sql = re.sub(r"--[^\n]*", "", sql)
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    return sql.strip().rstrip(";").strip()


def check_sql(sql: str) -> str | None:
    """Return an error message if the SQL is not a single read-only query."""
    if not sql:
        return "Empty query."
    if not re.match(r"^(SELECT|WITH|FROM)\b", sql, re.IGNORECASE):
        return "Only a single SELECT (or WITH ... SELECT) query is allowed."
    if ";" in sql:
        return "Only one statement is allowed (remove ';')."
    if m := FORBIDDEN.search(re.sub(r"'[^']*'", "''", sql)):  # ignore words inside string literals
        return f"Keyword {m.group(1).upper()} is not allowed; queries must be read-only."
    return None


def run_query(con: duckdb.DuckDBPyConnection, sql: str, timeout_s: float = 30.0,
              max_rows: int = 10_000) -> QueryResult:
    import time

    sql = clean_sql(sql)
    if err := check_sql(sql):
        return QueryResult(None, err)
    timer = threading.Timer(timeout_s, con.interrupt)
    start = time.perf_counter()
    timer.start()
    try:
        df = con.execute(f"SELECT * FROM ({sql}) AS q LIMIT {max_rows + 1}").df()
    except duckdb.InterruptException:
        return QueryResult(None, f"Query took longer than {timeout_s:.0f}s and was stopped.",
                           time.perf_counter() - start)
    except duckdb.Error as e:
        return QueryResult(None, f"{type(e).__name__}: {str(e).splitlines()[0]}", time.perf_counter() - start)
    finally:
        timer.cancel()
    if len(df) > max_rows:
        df = df.head(max_rows)
    return QueryResult(df, None, time.perf_counter() - start)


def result_to_text(df: pd.DataFrame, max_rows: int = 50) -> str:
    """Compact CSV preview of a result for a prompt, with numbers rounded to 2 decimals."""
    shown = df.head(max_rows).copy()
    for col in shown.select_dtypes("number").columns:
        shown[col] = shown[col].round(2)
    text = shown.to_csv(index=False).strip()
    if len(df) > max_rows:
        text += f"\n... ({len(df) - max_rows} more rows not shown)"
    return text
