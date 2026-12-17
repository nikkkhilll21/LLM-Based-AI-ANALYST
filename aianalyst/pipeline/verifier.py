"""Component 4 - Statistical verifier (methodology Section 4).

Each fact from the executor is checked with the rules that apply to it, and labelled
supported, weak (state with a caveat) or not_supported (never state as a finding).
Every check records what it computed, so each label can be audited.

  V1 number grounding        - in the narrator (aianalyst.pipeline.grounding)
  V2 sample adequacy         - orders behind a figure
  V3 difference significance - Mann-Whitney (means) / chi-square (rates)
  V4 change vs normal variation - z-score against the same change in other months
  V5 seasonality             - the same change one year earlier
  V6 mix effect              - does the difference reverse within a confounder?
  V7 outlier influence       - recompute without the single largest order
  V8 data completeness       - period outside the data, missing days, missing IDs
  V9 multiple comparisons    - extreme group vs the rest, Benjamini-Hochberg
"""
from __future__ import annotations

import calendar
import math
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from aianalyst import semantic
from aianalyst.pipeline.executor import (Execution, Fact, filter_sql, group_expr, group_where,
                                         metric_value, period_sql, q)
from aianalyst.pipeline.plan import TIME_GRAINS, Period

ALPHA = 0.05
N_MIN, N_WEAK = 10, 30            # V2
Z_UNUSUAL = 2.0                   # V4
SEASONAL_SHARE = 0.5              # V5: last year's change at least half this year's, same sign
MIX_SHARE = 0.6                   # V6: share of rows in strata where the difference reverses
OUTLIER_LEVEL, OUTLIER_SHRINK = 0.15, 0.5   # V7
COVERAGE_BASE, COVERAGE_NOW = 0.95, 0.85    # V8 missing days
NULL_SHARE = 0.05                 # V8 missing IDs
MAX_RANK_GROUPS = 60              # V9 is skipped above this many groups

HARD, SOFT = "not_supported", "weak"


@dataclass
class Check:
    id: str
    status: str                   # pass | fail | na
    severity: str | None = None   # for a failed check: weak or not_supported
    detail: str = ""


@dataclass
class Verified:
    fact: Fact
    checks: list[Check] = field(default_factory=list)

    @property
    def label(self) -> str:
        failed = [c for c in self.checks if c.status == "fail"]
        if any(c.severity == HARD for c in failed):
            return "not_supported"
        return "weak" if failed else "supported"

    @property
    def reasons(self) -> list[str]:
        return [f"{c.id}: {c.detail}" for c in self.checks if c.status == "fail"]

    def to_dict(self) -> dict:
        return {"fact": self.fact.text, "kind": self.fact.kind, "group": self.fact.group,
                "label": self.label, "checks": [asdict(c) for c in self.checks]}


class Ctx:
    """Everything the checks need: connection, semantic layer, execution, shared SQL."""

    def __init__(self, con, sl: semantic.SemanticLayer, ex: Execution):
        self.con, self.sl, self.ex, self.plan = con, sl, ex, ex.plan
        self.view = ex.view
        self.v = sl.views[ex.view]
        self.metric = sl.metrics[ex.plan.metric]
        self.where = filter_sql(con, sl, ex.plan, ex.view)
        self.judgement = ex.plan.intent == "judgement"
        lo, hi = con.execute(f"SELECT min({self.v.time_column}), max({self.v.time_column}) FROM {self.view}").fetchone()
        self.data_lo, self.data_hi = _as_date(lo), _as_date(hi)

    def subset(self, grp: str | None) -> str:
        return f"{self.where} AND {group_where(self.sl, self.plan, self.view, grp)}"

    def values(self, period: Period, where: str) -> np.ndarray:
        col = self.metric.value_column
        rows = self.con.execute(f"SELECT {col} FROM {self.view} WHERE {period_sql(self.sl, self.view, period)} "
                                f"AND {where} AND {col} IS NOT NULL").fetchall()
        return np.array([float(r[0]) for r in rows])

    def value(self, period: Period, where: str) -> float | None:
        return metric_value(self.con, self.sl, self.plan, self.view, period, where)[0]

    def without_top(self, period: Period, where: str, m: int) -> str:
        unit, col = self.v.unit_column, self.metric.value_column
        return (f"{where} AND {unit} NOT IN (SELECT {unit} FROM {self.view} WHERE "
                f"{period_sql(self.sl, self.view, period)} AND {where} ORDER BY {col} DESC LIMIT {m})")


def _as_date(x) -> date:
    return x if isinstance(x, date) and not hasattr(x, "hour") else date.fromisoformat(str(x)[:10])


def _ranges(days: list[date]) -> str:
    out, start, prev = [], None, None
    for d in sorted(days):
        if start is None:
            start = prev = d
        elif d == prev + timedelta(days=1):
            prev = d
        else:
            out.append((start, prev)); start = prev = d
    if start:
        out.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a} to {b}" for a, b in out[:5])


# ---------------------------------------------------------------- V2
def v2_sample(ctx: Ctx, fact: Fact) -> Check:
    needed = fact.kind in ("change", "difference") or ctx.metric.kind in ("mean", "rate")
    if not needed:
        return Check("V2", "na", detail="totals of a whole period do not depend on sample size")
    if fact.kind == "difference":
        t = ctx.ex.table[ctx.ex.table["period"] == "current"].set_index("grp")["n"]
        n = int(min(t.get(fact.numbers["group_a"], 0), t.get(fact.numbers["group_b"], 0)))
    else:
        n = int(fact.numbers.get("n", 0))
    if n < N_MIN:
        return Check("V2", "fail", HARD, f"only {n} orders behind this figure, too few to draw any conclusion")
    if n < N_WEAK:
        return Check("V2", "fail", SOFT, f"only {n} orders behind this figure, so it can swing a lot by chance")
    return Check("V2", "pass", detail=f"{n} orders")


# ---------------------------------------------------------------- V3
def v3_significance(ctx: Ctx, fact: Fact) -> Check:
    if fact.kind != "difference" or not ctx.judgement:
        return Check("V3", "na")
    if ctx.metric.kind not in ("mean", "rate") or not ctx.metric.value_column:
        return Check("V3", "na", detail="totals are counted, not sampled")
    a = ctx.values(fact.period, ctx.subset(fact.numbers["group_a"]))
    b = ctx.values(fact.period, ctx.subset(fact.numbers["group_b"]))
    if len(a) < 2 or len(b) < 2:
        return Check("V3", "na", detail="too few rows to test")
    if ctx.metric.kind == "rate":
        table = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
        p = float(stats.chi2_contingency(table).pvalue)
        test = "chi-square"
    else:
        p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        test = "Mann-Whitney"
    if p >= ALPHA:
        return Check("V3", "fail", HARD, f"the difference could be chance ({test} p = {p:.2f})")
    return Check("V3", "pass", detail=f"{test} p = {p:.2g}")


# ---------------------------------------------------------------- V6
def v6_mix(ctx: Ctx, fact: Fact) -> Check:
    if fact.kind != "difference" or not ctx.judgement or ctx.metric.kind not in ("mean", "rate"):
        return Check("V6", "na")
    col = ctx.metric.value_column
    gexpr = group_expr(ctx.sl, ctx.plan, ctx.view)
    a, b = fact.numbers["group_a"], fact.numbers["group_b"]
    overall = fact.numbers["a"] - fact.numbers["b"]
    for c in ctx.sl.confounders:
        dim = ctx.sl.dimensions[c]
        if c == ctx.plan.breakdown or ctx.view not in dim.views:
            continue
        rows = ctx.con.execute(
            f"SELECT {dim.column} AS s, ({gexpr}) AS g, avg({col}) AS m, count(*) AS n FROM {ctx.view} "
            f"WHERE {period_sql(ctx.sl, ctx.view, fact.period)} AND {ctx.where} GROUP BY 1, 2").df()
        piv = rows.pivot(index="s", columns="g", values="m")
        if a not in piv or b not in piv:
            continue
        weight = rows.groupby("s")["n"].sum()
        both = piv[[a, b]].dropna()
        if len(both) < 2:
            continue
        d = both[a] - both[b]
        reversed_ = d[np.sign(d) == -np.sign(overall)]
        share = weight[reversed_.index].sum() / weight[both.index].sum()
        if share >= MIX_SHARE:
            return Check("V6", "fail", HARD,
                         f"the overall difference reverses within {c}: in {len(reversed_)} of {len(both)} "
                         f"{c} groups ({share:.0%} of orders) it goes the other way, so it is driven by the {c} mix")
    return Check("V6", "pass", detail="no reversal within confounders")


# ---------------------------------------------------------------- V7
def v7_outliers(ctx: Ctx, fact: Fact) -> Check:
    if not ctx.judgement or not ctx.metric.value_column or ctx.metric.kind not in ("sum", "mean"):
        return Check("V7", "na")

    def m_for(period, where):
        # The single largest order. Removing the top 1% instead flags ordinary months, because
        # order values are heavy-tailed (the top 1% is ~13% of an average month's value).
        return 1

    def largest(period, where):
        return ctx.con.execute(f"SELECT max({ctx.metric.value_column}) FROM {ctx.view} WHERE "
                               f"{period_sql(ctx.sl, ctx.view, period)} AND {where}").fetchone()[0]

    if fact.kind == "level":
        w = ctx.subset(fact.group)
        m = m_for(fact.period, w)
        new = ctx.value(fact.period, ctx.without_top(fact.period, w, m))
        old = fact.numbers["value"]
        if old and new is not None and abs(new / old - 1) > OUTLIER_LEVEL:
            return Check("V7", "fail", SOFT, f"driven by one large order ({largest(fact.period, w):,.2f}): "
                         f"without it the figure is {new:,.2f} instead of {old:,.2f}")
        return Check("V7", "pass")

    if fact.kind == "change":
        w = ctx.subset(fact.group)
        cur_old, prev_old, ch = fact.numbers["value"], fact.numbers["previous"], fact.numbers["change_pct"]
        if ch is None or not prev_old:
            return Check("V7", "na")
        cur_new = ctx.value(fact.period, ctx.without_top(fact.period, w, m_for(fact.period, w)))
        prev_new = ctx.value(fact.compare_to, ctx.without_top(fact.compare_to, w, m_for(fact.compare_to, w)))
        if cur_new is None or not prev_new:
            return Check("V7", "na")
        new = 100 * (cur_new / prev_new - 1)
        if np.sign(new) != np.sign(ch) or abs(new) < OUTLIER_SHRINK * abs(ch):
            return Check("V7", "fail", SOFT, f"driven by one large order ({largest(fact.period, w):,.2f}): "
                         f"without it the change is {new:+.1f}% instead of {ch:+.1f}%")
        return Check("V7", "pass")

    # difference
    a, b, d = fact.numbers["group_a"], fact.numbers["group_b"], fact.numbers["difference_pct"]
    if d is None:
        return Check("V7", "na")
    wa, wb = ctx.subset(a), ctx.subset(b)
    na = ctx.value(fact.period, ctx.without_top(fact.period, wa, m_for(fact.period, wa)))
    nb = ctx.value(fact.period, ctx.without_top(fact.period, wb, m_for(fact.period, wb)))
    if na is None or not nb:
        return Check("V7", "na")
    new = 100 * (na / nb - 1)
    if np.sign(new) != np.sign(d) or abs(new) < OUTLIER_SHRINK * abs(d):
        return Check("V7", "fail", SOFT, f"driven by large single orders: without each group's largest order "
                     f"{a} is {new:+.1f}% relative to {b} instead of {d:+.1f}%")
    return Check("V7", "pass")


# ---------------------------------------------------------------- V8
def v8_completeness(ctx: Ctx, fact: Fact) -> list[Check]:
    severity = SOFT if fact.kind == "level" else HARD
    checks = []
    if fact.kind == "change" and fact.compare_to:
        months_a, months_b = _whole_months(fact.period), _whole_months(fact.compare_to)
        days_a = (fact.period.end_date - fact.period.start_date).days + 1
        days_b = (fact.compare_to.end_date - fact.compare_to.start_date).days + 1
        same_calendar = months_a is not None and months_a == months_b  # e.g. Feb vs Mar is still like-for-like
        if not same_calendar and abs(days_a / days_b - 1) > 0.03:
            # A caveat, not a rejection: the direction can still be clear (pilot 3: a shorter later period
            # that is still far higher must not be reported as "did not grow").
            checks.append(Check("V8", "fail", SOFT, f"the two periods have different lengths ({days_a} vs {days_b} "
                                                    "days), so the change is not like-for-like"))
    periods = [fact.period] + ([fact.compare_to] if fact.compare_to else [])
    w = ctx.subset(fact.group if fact.kind != "difference" else None)
    for p in periods:
        if p.end_date > ctx.data_hi or p.start_date < ctx.data_lo:
            checks.append(Check("V8", "fail", severity,
                                f"the data covers {ctx.data_lo} to {ctx.data_hi}, so {p.start} to {p.end} is incomplete"))
            continue
        tc = ctx.v.time_column
        open_days = {_as_date(r[0]) for r in ctx.con.execute(
            f"SELECT DISTINCT CAST({tc} AS DATE) FROM {ctx.view} WHERE {period_sql(ctx.sl, ctx.view, p)}").fetchall()}
        sub_days = {_as_date(r[0]) for r in ctx.con.execute(
            f"SELECT DISTINCT CAST({tc} AS DATE) FROM {ctx.view} WHERE {period_sql(ctx.sl, ctx.view, p)} AND {w}").fetchall()}
        base_p = Period(start=str(p.start_date - timedelta(days=90)), end=str(p.start_date - timedelta(days=1)))
        base_open = ctx.con.execute(f"SELECT count(DISTINCT CAST({tc} AS DATE)) FROM {ctx.view} WHERE "
                                    f"{period_sql(ctx.sl, ctx.view, base_p)}").fetchone()[0]
        base_sub = ctx.con.execute(f"SELECT count(DISTINCT CAST({tc} AS DATE)) FROM {ctx.view} WHERE "
                                   f"{period_sql(ctx.sl, ctx.view, base_p)} AND {w}").fetchone()[0]
        if open_days and base_open and base_sub / base_open >= COVERAGE_BASE:
            missing = sorted(open_days - sub_days)
            if len(sub_days & open_days) / len(open_days) < COVERAGE_NOW:
                checks.append(Check("V8", "fail", severity,
                                    f"no records on {len(missing)} trading days ({_ranges(missing)}) although this "
                                    f"normally has records every trading day: likely missing data"))
    if "customer_id" in ctx.metric.sql:
        share = ctx.con.execute(f"SELECT avg((customer_id IS NULL)::INT) FROM {ctx.view} WHERE "
                                f"{period_sql(ctx.sl, ctx.view, fact.period)} AND {w}").fetchone()[0] or 0
        if share > NULL_SHARE:
            checks.append(Check("V8", "fail", SOFT, f"{share:.0%} of orders have no customer ID, so the number "
                                                     f"of customers is understated"))
    return checks or [Check("V8", "pass")]


# ---------------------------------------------------------------- V4 + V5
def _whole_months(p: Period) -> int | None:
    s, e = p.start_date, p.end_date
    if s.day != 1 or e.day != calendar.monthrange(e.year, e.month)[1]:
        return None
    return (e.year - s.year) * 12 + e.month - s.month + 1


def _shift(p: Period, k: int) -> Period:
    def add(d: date, months: int, end: bool) -> date:
        y, m = divmod(d.month - 1 + months, 12)
        y, m = d.year + y, m + 1
        return date(y, m, calendar.monthrange(y, m)[1] if end else 1)
    return Period(start=str(add(p.start_date, k, False)), end=str(add(p.end_date, k, True)))


def v4_v5_change(ctx: Ctx, fact: Fact) -> list[Check]:
    if fact.kind != "change" or not ctx.judgement:
        return [Check("V4", "na"), Check("V5", "na")]
    cur, prev = fact.period, fact.compare_to
    length = _whole_months(cur)
    if length is None or _whole_months(prev) != length or fact.numbers["change_pct"] is None:
        return [Check("V4", "na", detail="needs whole-month periods of equal length"), Check("V5", "na")]
    lag = (cur.start_date.year - prev.start_date.year) * 12 + cur.start_date.month - prev.start_date.month
    # Full months available in the data.
    first = ctx.data_lo if ctx.data_lo.day == 1 else _shift(Period(start=str(ctx.data_lo), end=str(ctx.data_lo)), 1).start_date
    last_full = ctx.data_hi.day == calendar.monthrange(ctx.data_hi.year, ctx.data_hi.month)[1]
    last = ctx.data_hi if last_full else date(ctx.data_hi.year, ctx.data_hi.month, 1) - timedelta(days=1)
    w = ctx.subset(fact.group)
    cache: dict[int, float | None] = {}

    def change(k: int) -> float | None:
        if k not in cache:
            c, p = _shift(cur, k), _shift(prev, k)
            if min(c.start_date, p.start_date) < first or max(c.end_date, p.end_date) > last:
                cache[k] = None
            else:
                a, b = ctx.value(c, w), ctx.value(p, w)
                cache[k] = None if a is None or not b else 100 * (a / b - 1)
        return cache[k]

    now = fact.numbers["change_pct"]
    small = int(fact.numbers.get("n", 0)) < N_WEAK  # tiny samples: only their own noise is a fair yardstick
    shifts = [k for k in range(-36, 37) if k != 0 and change(k) is not None]
    checks = []
    z, basis = None, ""
    ref = None if small else (
        change(-12) if lag < 12 and change(-12) is not None else (change(12) if lag < 12 else None))
    if small:
        checks.append(Check("V5", "na", detail="too few orders to compare with last year"))
    elif ref is not None:
        seasonal = np.sign(ref) == np.sign(now) and abs(ref) >= SEASONAL_SHARE * abs(now)
        checks.append(Check("V5", "fail", HARD, f"a similar change ({ref:+.1f}%) happened in the same months one "
                            f"year apart: this is a seasonal pattern") if seasonal
                      else Check("V5", "pass", detail=f"same months one year apart: {ref:+.1f}%"))
        diffs = [change(k) - change(k - 12) for k in shifts if change(k - 12) is not None and k - 12 != 0]
        if len(diffs) >= 4:
            z = (now - ref) / (np.std(diffs, ddof=1) or 1e-9)
            basis = "compared with the same change one year apart"
        else:
            z, basis = None, ""
    else:
        checks.append(Check("V5", "na", detail="no matching period one year apart"))
        z, basis = None, ""
    if z is None:
        hist = [change(k) for k in shifts]
        if len(hist) >= 4:
            z = (now - np.mean(hist)) / (np.std(hist, ddof=1) or 1e-9)
            basis = "compared with the same kind of change in other months"
    peer_z = None if small else _peer_z(ctx, fact, now)
    if lag < 12 and basis.endswith("other months") and peer_z is not None:
        # Plain month-to-month history is dominated by seasonality (December to January always looks
        # extreme), so when last year is not available the peers, which share the season, decide.
        z, basis = None, ""
    if z is None and peer_z is None:
        return checks + [Check("V4", "na", detail="not enough history or peers")]
    peer_dim = ctx.plan.filters[0].dimension if ctx.plan.filters else "group"
    parts = []
    if z is not None:
        parts.append(f"{'similar to' if abs(z) < Z_UNUSUAL else 'unlike'} the usual change {basis} (z = {z:.1f})")
    if peer_z is not None:
        parts.append(f"{'similar to' if abs(peer_z) < Z_UNUSUAL else 'unlike'} the change in the other "
                     f"{peer_dim} values over the same months (z = {peer_z:.1f})")
    detail = "; ".join(parts)
    if max(abs(z or 0), abs(peer_z or 0)) < Z_UNUSUAL:
        checks.append(Check("V4", "fail", HARD, f"the change is within normal variation: {detail}"))
    else:
        checks.append(Check("V4", "pass", detail=f"unusual change: {detail}"))
    return checks


def _peer_z(ctx: Ctx, fact: Fact, now: float, max_peers: int = 60) -> float | None:
    """How unusual the change is compared with the same change in peer groups: e.g. one region
    against the other regions over the same months. This also controls for seasonality."""
    fs = ctx.plan.filters
    if ctx.plan.breakdown is not None or len(fs) != 1 or len(fs[0].values) != 1:
        return None
    dim = ctx.sl.dimensions[fs[0].dimension]
    if ctx.view not in dim.views:
        return None
    peers = [r[0] for r in ctx.con.execute(f"SELECT DISTINCT {dim.column} FROM {ctx.view} "
                                           f"WHERE {dim.column} IS NOT NULL").fetchall()
             if str(r[0]).lower() != fs[0].values[0].lower()]
    if len(peers) > max_peers:
        return None
    changes = []
    for pv in peers:
        w = f"lower({dim.column}) = lower({q(str(pv))})"
        a, n = metric_value(ctx.con, ctx.sl, ctx.plan, ctx.view, fact.period, w)
        b, _ = metric_value(ctx.con, ctx.sl, ctx.plan, ctx.view, fact.compare_to, w)
        if n >= N_WEAK and a is not None and b:
            changes.append(100 * (a / b - 1))
    if len(changes) < 3:
        return None
    return (now - np.mean(changes)) / (np.std(changes, ddof=1) or 1e-9)


# ---------------------------------------------------------------- V9
def v9_ranking(ctx: Ctx) -> Check | None:
    plan = ctx.plan
    if not ctx.judgement or plan.breakdown is None or plan.breakdown in TIME_GRAINS or plan.versus_rest:
        return None
    if ctx.ex.n_groups < 3:
        return None
    if not ctx.metric.value_column or ctx.ex.n_groups > MAX_RANK_GROUPS:
        return Check("V9", "na", detail="ranking cannot be tested for this metric")
    gexpr = group_expr(ctx.sl, plan, ctx.view)
    df = ctx.con.execute(f"SELECT ({gexpr}) AS g, {ctx.metric.value_column} AS v FROM {ctx.view} WHERE "
                         f"{period_sql(ctx.sl, ctx.view, plan.period)} AND {ctx.where} AND {ctx.metric.value_column} IS NOT NULL").df()
    groups = list(df["g"].unique())
    pvals = []
    for g in groups:
        a, b = df.loc[df["g"] == g, "v"].to_numpy(), df.loc[df["g"] != g, "v"].to_numpy()
        if ctx.metric.kind == "rate":
            pvals.append(stats.chi2_contingency([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]).pvalue)
        else:
            pvals.append(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 1 else 1.0)
    adj = dict(zip(groups, multipletests(pvals, method="fdr_bh")[1]))
    extreme = ctx.ex.facts[0].group
    p = float(adj.get(extreme, 1.0))
    if p >= ALPHA:
        return Check("V9", "fail", HARD, f"no {plan.breakdown} stands out: after comparing all {len(groups)} "
                     f"against the rest, {extreme} is within chance (adjusted p = {p:.2f})")
    return Check("V9", "pass", detail=f"{extreme} differs from the rest (adjusted p = {p:.2g})")


# ---------------------------------------------------------------- main
def verify(con, sl: semantic.SemanticLayer, ex: Execution) -> list[Verified]:
    ctx = Ctx(con, sl, ex)
    out = []
    for fact in ex.facts:
        checks = [v2_sample(ctx, fact), v3_significance(ctx, fact), *v4_v5_change(ctx, fact),
                  v6_mix(ctx, fact), v7_outliers(ctx, fact), *v8_completeness(ctx, fact)]
        out.append(Verified(fact, checks))
    rank_check = v9_ranking(ctx)
    if rank_check and out:
        out[0].checks.append(rank_check)
    return out
