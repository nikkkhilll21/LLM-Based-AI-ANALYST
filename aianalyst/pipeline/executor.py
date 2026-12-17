"""Component 3 - Executor: plan -> SQL from fixed templates -> facts.

All numbers, including derived ones (percentage changes, differences), are computed here
in code. A1, A2 and P receive identical facts, so differences between them come only
from the verifier and the narrator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from aianalyst import semantic
from aianalyst.pipeline.plan import TIME_GRAINS, AnalysisPlan, Period, PlanError

MAX_GROUPS_REPORTED = 10


def q(s: str) -> str:
    """SQL string literal."""
    return "'" + str(s).replace("'", "''") + "'"


@dataclass
class Fact:
    kind: str                 # level | change | difference
    group: str | None
    text: str
    numbers: dict             # name -> value, all derived in code
    period: Period
    compare_to: Period | None = None


@dataclass
class Execution:
    plan: AnalysisPlan
    view: str
    sql: str
    table: pd.DataFrame       # columns: period, grp, value, n
    facts: list[Fact] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    n_groups: int = 1


def fmt(value, unit: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if unit == "gbp":
        return f"£{value:,.2f}"
    if unit == "pct":
        return f"{value:.1f}%"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def pct(new, old) -> float | None:
    if old in (None, 0) or new is None or pd.isna(old) or pd.isna(new):
        return None
    return round(100 * (new / old - 1), 1)


def choose_view(sl: semantic.SemanticLayer, plan: AnalysisPlan) -> str:
    metric = sl.metrics[plan.metric]
    needed = {f.dimension for f in plan.filters}
    if plan.breakdown in sl.dimensions:
        needed.add(plan.breakdown)
    if all(metric.view in sl.dimensions[d].views for d in needed):
        return metric.view
    if metric.kind == "sum":  # sums can move to a finer view; counts and means cannot
        for v in sl.views:
            if all(v in sl.dimensions[d].views for d in needed):
                return v
    raise PlanError(f"metric {plan.metric} cannot be split by {', '.join(sorted(needed))}")


def time_expr(grain: str, col: str) -> str:
    return {
        "month": f"strftime({col}, '%Y-%m')",
        "quarter": f"strftime({col}, '%Y') || '-Q' || quarter({col})",
        "year": f"CAST(year({col}) AS VARCHAR)",
        "weekday": f"dayname({col})",
    }[grain]


def group_expr(sl, plan: AnalysisPlan, view: str) -> str:
    if plan.breakdown is None:
        return "'all'"
    if plan.breakdown in TIME_GRAINS:
        return time_expr(plan.breakdown, sl.views[view].time_column)
    col = sl.dimensions[plan.breakdown].column
    if plan.versus_rest:
        return f"CASE WHEN lower({col}) = lower({q(plan.versus_rest)}) THEN {q(plan.versus_rest)} ELSE 'all others' END"
    return f"CAST({col} AS VARCHAR)"


def filter_sql(con, sl, plan: AnalysisPlan, view: str, notes: list[str] | None = None) -> str:
    """Filters match values case-insensitively; unknown values fall back to a contains-match."""
    parts = []
    for f in plan.filters:
        col = sl.dimensions[f.dimension].column
        known = {str(r[0]).lower() for r in con.execute(f"SELECT DISTINCT {col} FROM {view}").fetchall()}
        exact = [v for v in f.values if v.lower() in known]
        loose = [v for v in f.values if v.lower() not in known]
        conds = []
        if exact:
            conds.append(f"lower({col}) IN ({', '.join(q(v.lower()) for v in exact)})")
        for v in loose:
            conds.append(f"{col} ILIKE {q('%' + v + '%')}")
            if notes is not None:
                notes.append(f"No {f.dimension} is exactly '{v}'; matched names containing it.")
        parts.append("(" + " OR ".join(conds) + ")")
    return " AND ".join(parts) if parts else "TRUE"


def period_sql(sl, view: str, p: Period) -> str:
    tc = sl.views[view].time_column
    return f"{tc} BETWEEN DATE {q(p.start)} AND DATE {q(p.end)}"


def aggregate_sql(sl, plan, view, period: Period, where: str, gexpr: str) -> str:
    m = sl.metrics[plan.metric]
    unit = sl.views[view].unit_column
    return (f"SELECT {gexpr} AS grp, {m.sql} AS value, count(DISTINCT {unit}) AS n FROM {view} "
            f"WHERE {period_sql(sl, view, period)} AND {where} GROUP BY 1")


def metric_value(con, sl, plan: AnalysisPlan, view: str, period: Period, where: str = "TRUE") -> tuple[float | None, int]:
    """One aggregated value (and its order count) for an arbitrary period and subset."""
    m = sl.metrics[plan.metric]
    unit = sl.views[view].unit_column
    v, n = con.execute(f"SELECT {m.sql}, count(DISTINCT {unit}) FROM {view} "
                       f"WHERE {period_sql(sl, view, period)} AND {where}").fetchone()
    return (None if v is None else float(v)), int(n)


def group_where(sl, plan: AnalysisPlan, view: str, grp: str | None) -> str:
    """SQL condition selecting one reported group of the breakdown."""
    if grp is None or plan.breakdown is None:
        return "TRUE"
    return f"({group_expr(sl, plan, view)}) = {q(grp)}"


def execute(con, sl: semantic.SemanticLayer, plan: AnalysisPlan) -> Execution:
    view = choose_view(sl, plan)
    notes: list[str] = []
    where = filter_sql(con, sl, plan, view, notes)
    gexpr = group_expr(sl, plan, view)
    unit = sl.metrics[plan.metric].unit

    sql_cur = aggregate_sql(sl, plan, view, plan.period, where, gexpr)
    cur = con.execute(sql_cur).df().assign(period="current")
    sqls = [sql_cur]
    prev = None
    if plan.compare_to:
        sql_prev = aggregate_sql(sl, plan, view, plan.compare_to, where, gexpr)
        prev = con.execute(sql_prev).df().assign(period="previous")
        sqls.append(sql_prev)
    table = pd.concat([cur, prev]) if prev is not None else cur
    if cur.empty or cur["value"].isna().all():
        raise PlanError("no data matches this plan (check the period and filters)")

    # Order groups: chronological for time grains, otherwise by value.
    if plan.breakdown in TIME_GRAINS:
        cur = cur.sort_values("grp")
    elif prev is not None and plan.rank:  # "which grew fastest": rank by change, not by size
        prev_vals = prev.set_index("grp")["value"]
        cur = cur.assign(_chg=[pct(v, prev_vals.get(g)) for g, v in zip(cur["grp"], cur["value"])])
        cur = cur.sort_values("_chg", ascending=(plan.rank == "bottom"), na_position="last").drop(columns="_chg")
    else:
        cur = cur.sort_values("value", ascending=(plan.rank == "bottom"))
    n_groups = len(cur)
    shown = cur.head(MAX_GROUPS_REPORTED)
    if n_groups > MAX_GROUPS_REPORTED:
        notes.append(f"{n_groups} groups in total; the {'lowest' if plan.rank == 'bottom' else 'highest'} "
                     f"{MAX_GROUPS_REPORTED} are shown.")

    ex = Execution(plan, view, ";\n".join(sqls), table, notes=notes, n_groups=n_groups)
    p, c = plan.period, plan.compare_to
    label = lambda g: "" if plan.breakdown is None else f"{g}: "  # noqa: E731
    span = lambda per: f"{per.start} to {per.end}"  # noqa: E731

    for _, row in shown.iterrows():
        g = None if plan.breakdown is None else str(row["grp"])
        val, n = row["value"], int(row["n"])
        if prev is not None:
            prow = prev[prev["grp"] == row["grp"]]
            pval = float(prow["value"].iloc[0]) if not prow.empty else None
            ch = pct(val, pval)
            ex.facts.append(Fact(
                "change", g,
                f"{label(g)}{plan.metric} {fmt(val, unit)} ({span(p)}) vs {fmt(pval, unit)} ({span(c)}), "
                f"change {'n/a' if ch is None else f'{ch:+.1f}%'}",
                {"value": val, "previous": pval, "change_pct": ch, "n": n}, p, c))
        else:
            ex.facts.append(Fact("level", g, f"{label(g)}{plan.metric} {fmt(val, unit)} ({span(p)}), {n:,} orders",
                                 {"value": val, "n": n}, p))

    if prev is None and n_groups == 2 and plan.breakdown not in TIME_GRAINS:
        a, b = cur.iloc[0], cur.iloc[1]
        d = pct(a["value"], b["value"])
        ex.facts.append(Fact(
            "difference", f"{a['grp']} vs {b['grp']}",
            f"{a['grp']} {fmt(a['value'], unit)} vs {b['grp']} {fmt(b['value'], unit)}: "
            f"{a['grp']} is {'n/a' if d is None else f'{d:+.1f}%'} relative to {b['grp']}",
            {"a": float(a["value"]), "b": float(b["value"]), "difference_pct": d,
             "group_a": str(a["grp"]), "group_b": str(b["grp"])}, p))
    return ex
