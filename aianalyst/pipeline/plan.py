"""Component 2 - Planner: question -> structured analysis plan (never SQL).

The model fills a JSON form whose metric and dimension fields are restricted to names
in the semantic layer, so it cannot ask for something the data does not define.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, create_model

from aianalyst import semantic

TIME_GRAINS = ("month", "quarter", "year", "weekday")


class Filter(BaseModel):
    dimension: str
    values: list[str]


class Period(BaseModel):
    start: str  # YYYY-MM-DD, inclusive
    end: str

    @property
    def start_date(self) -> date:
        return date.fromisoformat(self.start)

    @property
    def end_date(self) -> date:
        return date.fromisoformat(self.end)


class AnalysisPlan(BaseModel):
    intent: Literal["fact", "judgement"]
    metric: str
    breakdown: Optional[str] = None      # a dimension name or a time grain
    versus_rest: Optional[str] = None    # with a dimension breakdown: this value vs all others
    filters: list[Filter] = []
    period: Period
    compare_to: Optional[Period] = None  # an earlier period to compare with
    rank: Optional[Literal["top", "bottom"]] = None


class PlanError(ValueError):
    """The plan does not fit the semantic layer or the data."""


def plan_schema(sl: semantic.SemanticLayer) -> type[BaseModel]:
    """A copy of AnalysisPlan whose names are enums of this dataset's metrics and dimensions."""
    dims = tuple(sl.dimensions)
    filter_model = create_model("PlanFilter", dimension=(Literal[dims], ...), values=(list[str], ...))
    return create_model(
        "Plan",
        intent=(Literal["fact", "judgement"], ...),
        metric=(Literal[tuple(sl.metrics)], ...),
        breakdown=(Optional[Literal[dims + TIME_GRAINS]], None),
        versus_rest=(Optional[str], None),
        filters=(list[filter_model], []),
        period=(Period, ...),
        compare_to=(Optional[Period], None),
        rank=(Optional[Literal["top", "bottom"]], None),
    )


def validate_plan(plan: AnalysisPlan, sl: semantic.SemanticLayer) -> AnalysisPlan:
    if plan.metric not in sl.metrics:
        raise PlanError(f"unknown metric {plan.metric!r}")
    if plan.breakdown and plan.breakdown not in sl.dimensions and plan.breakdown not in TIME_GRAINS:
        raise PlanError(f"unknown breakdown {plan.breakdown!r}")
    if plan.versus_rest and plan.breakdown not in sl.dimensions:
        raise PlanError("versus_rest needs a dimension breakdown")
    if plan.compare_to and plan.breakdown in TIME_GRAINS:
        raise PlanError("a time breakdown cannot be combined with compare_to")
    for f in plan.filters:
        if f.dimension not in sl.dimensions:
            raise PlanError(f"unknown filter dimension {f.dimension!r}")
        if not f.values:
            raise PlanError(f"filter on {f.dimension} has no values")
    for p in [plan.period] + ([plan.compare_to] if plan.compare_to else []):
        try:
            if p.start_date > p.end_date:
                raise PlanError(f"period starts after it ends: {p.start} > {p.end}")
        except ValueError as e:
            raise PlanError(f"bad date in period: {e}") from e
    if plan.compare_to:
        if plan.compare_to.start_date > plan.period.start_date:  # given the wrong way round: swap
            plan = plan.model_copy(update={"period": plan.compare_to, "compare_to": plan.period})
        if plan.compare_to.end_date >= plan.period.start_date:
            raise PlanError(f"the two periods overlap ({plan.compare_to.start}..{plan.compare_to.end} and "
                            f"{plan.period.start}..{plan.period.end}); 'period' must be the later period and "
                            "'compare_to' a separate earlier period of the same length")
    return plan


BOTTOM_WORDS = re.compile(r"\b(lowest|worst|smallest|fewest|bottom|weakest)\b|(?<!at )\bleast\b")
TOP_WORDS = re.compile(r"\b(highest|best|most|largest|biggest|top|strongest)\b")


def missing_named_values(plan: AnalysisPlan, question: str, sl: semantic.SemanticLayer, con) -> dict[str, list[str]]:
    """Named values in the question (a store, region, category, country...) that the plan does not use.
    Only proper names are checked (values starting with a capital), so ordinary words such as 'online'
    or 'store' never count."""
    covered_vals = {v.lower() for f in plan.filters for v in f.values} | (
        {plan.versus_rest.lower()} if plan.versus_rest else set())
    text = question.lower()
    missing: dict[str, list[str]] = {}
    for name, (values, n_values) in _named_values(sl, con).items():
        for v in values:
            lv = v.lower()
            if not re.search(rf"(?<![a-z]){re.escape(lv)}(?![a-z])", text):
                continue
            if lv in covered_vals or any(lv in c for c in covered_vals):  # "Leeds" within "Leeds Outlet"
                continue
            if plan.breakdown == name and (not plan.versus_rest or n_values == 2):  # the split covers it
                continue
            missing.setdefault(name, []).append(v)
    return missing


def repair_plan(plan: AnalysisPlan, question: str, sl: semantic.SemanticLayer, con) -> tuple[AnalysisPlan, list[str]]:
    """Deterministic fixes for what the question states outright; raises PlanError when the plan
    contradicts the question in a way code cannot settle (the model is then asked again).

    - A named store/region/category/country missing from the plan is added as a filter
      (and becomes the breakdown when two or more values of it are named).
    - 'lowest/worst' or 'highest/best' with a breakdown but no rank sets the rank.
    """
    repairs = []
    text = question.lower()
    filters = [f.model_copy(deep=True) for f in plan.filters]
    breakdown = plan.breakdown
    conflicts = []
    for dim, vals in missing_named_values(plan, question, sl, con).items():
        if plan.breakdown == dim:  # e.g. versus_rest on another value: code cannot tell what was meant
            conflicts += [f"{v} ({dim})" for v in vals]
            continue
        existing = next((f for f in filters if f.dimension == dim), None)
        if existing:
            existing.values = existing.values + vals
        else:
            existing = Filter(dimension=dim, values=vals)
            filters.append(existing)
        repairs.append(f"added filter {dim} = {', '.join(vals)} (named in the question)")
        if len(existing.values) >= 2 and breakdown is None:
            breakdown = dim
            repairs.append(f"set breakdown = {dim} to compare the named values")
    if conflicts:
        raise PlanError(f"the question names {', '.join(conflicts)} but the plan's versus_rest split does not "
                        "keep it separate; filter on every named value and use that dimension as the breakdown")
    rank = plan.rank
    if rank is None and breakdown in sl.dimensions and not plan.versus_rest:
        bottom, top = bool(BOTTOM_WORDS.search(text)), bool(TOP_WORDS.search(text))
        if bottom != top:
            rank = "bottom" if bottom else "top"
            repairs.append(f"set rank = {rank} from the question's wording")
    plan = plan.model_copy(update={"filters": filters, "breakdown": breakdown, "rank": rank})
    return validate_plan(plan, sl), repairs


_NAMED_CACHE: dict[str, dict[str, tuple[list[str], int]]] = {}


def _named_values(sl: semantic.SemanticLayer, con, max_values: int = 60, tiny: int = 5) -> dict[str, tuple[list[str], int]]:
    """dimension -> (values a question can name, total number of values), for small dimensions only.

    Proper names (starting with a capital) always count. In very small dimensions (<= `tiny` values,
    e.g. channel = online/store) lower-case values count too, except a value that is itself a
    dimension name ('store'), which appears in ordinary phrases such as 'the Leeds store'."""
    if sl.dataset not in _NAMED_CACHE:
        out = {}
        dim_names = {n.lower() for n in sl.dimensions}
        for name, d in sl.dimensions.items():
            vals = [str(r[0]) for r in con.execute(
                f"SELECT DISTINCT {d.column} FROM {d.views[0]} WHERE {d.column} IS NOT NULL").fetchall()]
            if len(vals) <= max_values:
                named = [v for v in vals if len(v) >= 3 and (v[0].isupper() or
                                                             (len(vals) <= tiny and v.lower() not in dim_names))]
                out[name] = (named, len(vals))
        _NAMED_CACHE[sl.dataset] = out
    return _NAMED_CACHE[sl.dataset]


def planner_prompt(sl: semantic.SemanticLayer, con) -> str:
    """System prompt: the menu of metrics and dimensions, the data's date range, rules, examples."""
    view0 = next(iter(sl.views.values()))
    lo, hi = con.execute(f"SELECT min({view0.time_column}), max({view0.time_column}) FROM {next(iter(sl.views))}").fetchone()
    metrics = "\n".join(f"- {n}: {m.description}" for n, m in sl.metrics.items())
    dims = []
    for n, d in sl.dimensions.items():
        v = d.views[0]
        k = con.execute(f"SELECT count(DISTINCT {d.column}) FROM {v}").fetchone()[0]
        ex = [r[0] for r in con.execute(
            f"SELECT {d.column} FROM {v} WHERE {d.column} IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC LIMIT 8").fetchall()]
        dims.append(f"- {n}: {d.description}. {k} values, e.g. {', '.join(map(str, ex))}")
    examples = "\n".join(f"Question: {e['question']}\nPlan: {json.dumps(e['plan'])}" for e in sl.planner_examples)
    return (
        "You turn a small-business owner's question into an analysis plan (JSON). You never write SQL "
        "and never calculate anything yourself.\n\n"
        f"Business: {sl.description.strip()}\nData covers {lo} to {hi}.\n\n"
        f"Metrics:\n{metrics}\n\nDimensions:\n" + "\n".join(dims) + "\n\n"
        "Rules:\n"
        "- intent: 'judgement' only if the question asks whether something is real, unusual, significant, "
        "better or worse, why it happened, or what to do. Questions asking what a figure was, or how it "
        "changed or compared, are 'fact'.\n"
        "- period: the dates the question asks about, as full calendar periods. A year is 1 Jan to 31 Dec; "
        "Q1 = Jan-Mar, Q2 = Apr-Jun, Q3 = Jul-Sep, Q4 = Oct-Dec; a month is its first to last day.\n"
        "- compare_to: when the question compares two periods or asks about a change, 'period' is the LATER "
        "period and 'compare_to' the EARLIER one. They never overlap and normally have the same length "
        "(Q2 2024 vs Q2 2025: period = 2025-04-01..2025-06-30, compare_to = 2024-04-01..2024-06-30).\n"
        f"- breakdown: a dimension or a time grain ({', '.join(TIME_GRAINS)}) to split the result by.\n"
        "- filters: add a filter for EVERY specific store, region, category, country, product, channel or "
        "person the question names. If it compares two named values (A vs B), filter on both and use that "
        "dimension as the breakdown.\n"
        "- versus_rest: only when the question compares ONE value with everything else (e.g. 'X vs the rest').\n"
        "- rank: 'top' for highest/best/most, 'bottom' for lowest/worst/least.\n\n"
        f"Examples:\n{examples}"
    )


def make_plan(question: str, sl: semantic.SemanticLayer, con, structured_fn, model: str,
              history: list[dict] | None = None):
    """Returns (plan, LLMResult, repairs). `history` holds earlier rejected plans and the reasons,
    so a re-asked model sees what to correct. A rejected plan raises PlanError carrying the
    model's output and the LLM call (so the attempt is still logged and costed)."""
    schema = plan_schema(sl)
    messages = [{"role": "system", "content": planner_prompt(sl, con)},
                {"role": "user", "content": f"Question: {question}"}] + (history or [])
    out, res = structured_fn(messages, schema, model=model)
    try:
        plan = validate_plan(AnalysisPlan.model_validate(out.model_dump()), sl)
        plan, repairs = repair_plan(plan, question, sl, con)
    except PlanError as e:
        e.llm_result, e.plan_json = res, out.model_dump_json()
        raise
    return plan, res, repairs
