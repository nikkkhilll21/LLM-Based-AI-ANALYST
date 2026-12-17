"""Semantic layer: governed definitions of tables, business rules, views, metrics, dimensions.

Every system opens the data through `connect`, which is read-only and cannot reach files
outside the database. The baselines receive only the plain-text descriptions
(`schema_text`, `rules_text`); the pipeline also uses the governed views and metrics.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import duckdb
import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


class View(BaseModel):
    description: str
    time_column: str
    unit_column: str  # identifies one order/invoice: used for sample sizes and outlier removal
    sql: str


class Metric(BaseModel):
    description: str
    view: str
    sql: str
    unit: Literal["gbp", "n", "pct"]
    kind: Literal["sum", "count", "mean", "rate", "distinct"]
    value_column: str | None = None  # row-level values, for the verifier's statistical tests


class Dimension(BaseModel):
    column: str
    description: str
    views: list[str]


class SemanticLayer(BaseModel):
    dataset: str
    database: str
    currency: str
    description: str
    tables: dict[str, str]
    business_rules: list[str]
    export_sql: str
    views: dict[str, View]
    metrics: dict[str, Metric]
    dimensions: dict[str, Dimension]
    confounders: list[str]
    planner_examples: list[dict] = []

    @property
    def db_path(self) -> Path:
        return ROOT / self.database


@lru_cache(maxsize=None)
def load(dataset: str) -> SemanticLayer:
    raw = yaml.safe_load((CONFIG_DIR / f"semantic_{dataset}.yaml").read_text(encoding="utf-8"))
    sl = SemanticLayer.model_validate(raw)
    for name, m in sl.metrics.items():
        if m.view not in sl.views:
            raise ValueError(f"metric {name} uses unknown view {m.view}")
    for name, d in sl.dimensions.items():
        if unknown := set(d.views) - set(sl.views):
            raise ValueError(f"dimension {name} uses unknown views {unknown}")
    if unknown := set(sl.confounders) - set(sl.dimensions):
        raise ValueError(f"unknown confounders {unknown}")
    return sl


def connect(dataset: str, with_views: bool = True, db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection with external access disabled; governed views optional.

    `db_path` lets tests point the same semantic layer at another copy of the data
    (e.g. a synthetic dataset generated with a different seed).
    """
    sl = load(dataset)
    con = duckdb.connect(str(db_path or sl.db_path), read_only=True, config={"enable_external_access": False})
    if with_views:
        for name, view in sl.views.items():  # order matters: later views build on earlier ones
            con.execute(f"CREATE TEMP VIEW {name} AS {view.sql}")
    return con


def rules_text(sl: SemanticLayer) -> str:
    return "\n".join(f"- {r}" for r in sl.business_rules)


def schema_text(con: duckdb.DuckDBPyConnection, sl: SemanticLayer, max_values: int = 12) -> str:
    """Plain-text description of the raw tables: purpose, row count, columns, example values."""
    parts = []
    for table, purpose in sl.tables.items():
        n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        cols = con.execute(f"DESCRIBE {table}").fetchall()
        lines = [f"TABLE {table} ({n:,} rows): {purpose.strip()}"]
        for col, ctype, *_ in cols:
            note = ""
            if ctype == "VARCHAR":
                k = con.execute(f'SELECT count(DISTINCT "{col}") FROM {table}').fetchone()[0]
                if k <= max_values:
                    vals = [r[0] for r in con.execute(
                        f'SELECT DISTINCT "{col}" FROM {table} WHERE "{col}" IS NOT NULL ORDER BY 1').fetchall()]
                    note = f" values: {', '.join(map(str, vals))}"
                else:
                    ex = [r[0] for r in con.execute(
                        f'SELECT DISTINCT "{col}" FROM {table} WHERE "{col}" IS NOT NULL ORDER BY 1 LIMIT 3').fetchall()]
                    note = f" e.g. {', '.join(map(str, ex))} ({k:,} distinct)"
            lines.append(f"  - {col} {ctype}{note}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)
