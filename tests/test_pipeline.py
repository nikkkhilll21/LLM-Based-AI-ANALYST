"""Pipeline tests: verifier on planted effects (seed-7 data, not the benchmark's seed 42),
grounding, planner validation, and A1/A2/P end to end with a fake LLM."""
import json

import pytest

from aianalyst import semantic
from aianalyst.data.generate_synthetic import Config, generate, write_outputs
from aianalyst.llm import LLMResult
from aianalyst.pipeline import grounding
from aianalyst.pipeline.executor import execute
from aianalyst.pipeline.plan import AnalysisPlan, PlanError, plan_schema, repair_plan, validate_plan
from aianalyst.pipeline.verifier import verify
from aianalyst.run import load_questions
from aianalyst.systems.pipeline_systems import FullPipeline, PipelineNoVerifier, PipelineRulesAsInstructions
# Plain import: pytest puts this folder on sys.path. "tests.verifier_cases" breaks wherever another
# installed package ships its own top-level "tests" module (as on Kaggle's image).
from verifier_cases import cases, main_fact

@pytest.fixture(scope="module")
def seed7(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth_seed7")
    tables, manifest = generate(Config(seed=7))
    write_outputs(tables, manifest, out)
    return out / "sme.duckdb", json.loads((out / "manifest.json").read_text())


def fake(text="ok"):
    return LLMResult(text=text, model="fake", prompt_tokens=10, output_tokens=5, seconds=0.01)


# ---------------------------------------------------------------- verifier on planted effects
@pytest.mark.parametrize("idx", range(10))
def test_verifier_on_planted_effect(seed7, idx):
    db, manifest = seed7
    name, plan, want_label, want_check = cases(manifest)[idx]
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic", db_path=db)
    v = main_fact(verify(con, sl, execute(con, sl, validate_plan(AnalysisPlan.model_validate(plan), sl))))
    failed = [c.id for c in v.checks if c.status == "fail"]
    if want_label == "caveat":
        assert v.label in ("weak", "not_supported"), (name, v.to_dict())
    else:
        assert v.label == want_label, (name, v.to_dict())
    if want_check:
        assert want_check in failed, (name, v.to_dict())


# ---------------------------------------------------------------- grounding (V1)
def test_extract_numbers_skips_dates_years_and_small_counts():
    nums = [v for _, v in grounding.extract_numbers(
        "In 2025 (2025-03-01 to 2025-03-31) revenue was £248,842.70, down 17.4%, across 12 reps and 3.2 million units.")]
    assert nums == [248842.70, 17.4, 3.2e6]


def test_grounding_accepts_rounding_and_rejects_inventions():
    allowed = grounding.allowed_numbers(["revenue £248,842.70 vs £301,310.80, change -17.4%"])
    assert grounding.ungrounded("Revenue fell 17.4% to £248,842.70 (about £248,843).", allowed) == []
    assert grounding.ungrounded("Revenue was about £249,000.", allowed) == []  # within 0.5%
    assert grounding.ungrounded("Revenue was £260,000, down 20%.", allowed) == ["£260,000", "20%"]


# ---------------------------------------------------------------- planner
def test_plan_schema_restricts_metric_names():
    schema = plan_schema(semantic.load("synthetic")).model_json_schema()
    assert "revenue" in json.dumps(schema) and "net_revenue" not in json.dumps(schema)


@pytest.mark.parametrize("bad", [
    {"metric": "profit"},
    {"breakdown": "colour"},
    {"versus_rest": "South"},
    {"period": {"start": "2025-12-31", "end": "2025-01-01"}},
])
def test_validate_plan_rejects_bad_plans(bad):
    plan = {"intent": "fact", "metric": "revenue", "period": {"start": "2025-01-01", "end": "2025-12-31"}, **bad}
    with pytest.raises(PlanError):
        validate_plan(AnalysisPlan.model_validate(plan), semantic.load("synthetic"))


def _plan(**kw):
    base = {"intent": "fact", "metric": "revenue", "period": {"start": "2025-01-01", "end": "2025-12-31"}}
    return AnalysisPlan.model_validate({**base, **kw})


def test_reversed_periods_are_swapped():
    p = validate_plan(_plan(period={"start": "2024-04-01", "end": "2024-06-30"},
                            compare_to={"start": "2025-04-01", "end": "2025-06-30"}), semantic.load("synthetic"))
    assert p.period.start == "2025-04-01" and p.compare_to.start == "2024-04-01"


def test_overlapping_periods_rejected():
    with pytest.raises(PlanError, match="overlap"):
        validate_plan(_plan(period={"start": "2024-04-01", "end": "2025-06-30"},
                            compare_to={"start": "2024-04-01", "end": "2024-06-30"}), semantic.load("synthetic"))


@pytest.mark.parametrize("question,plan,expect", [
    # (question, plan given, expected filters/breakdown/rank after repair, or "error")
    ("Why did Textiles revenue fall?", {}, {"filters": {"category": ["Textiles"]}}),
    ("Did Brighton beat Norwich?", {}, {"filters": {"store": ["Brighton", "Norwich"]}, "breakdown": "store"}),
    ("Did Brighton beat Norwich?", {"breakdown": "store", "versus_rest": "Brighton"}, "error"),  # Norwich lumped in
    ("How did the Leeds Outlet do?", {"filters": [{"dimension": "store", "values": ["Leeds Outlet"]}]},
     {"filters": {"store": ["Leeds Outlet"]}}),
    ("Do Trade customers spend more than Retail ones?", {"breakdown": "segment", "versus_rest": "Trade"}, {}),
    ("Which sales rep had the lowest revenue?", {"breakdown": "sales_rep"}, {"rank": "bottom"}),
    ("Which region had the most revenue?", {"breakdown": "region"}, {"rank": "top"}),
    ("Among regions with at least 100 orders, which has the highest revenue?", {"breakdown": "region"}, {"rank": "top"}),
    ("Are online orders bigger than store orders?", {"breakdown": "channel"}, {}),
    # pilot 3: the 8B model ignored "online"; lower-case values of tiny dimensions are now checked
    ("How did the number of online orders change?", {}, {"filters": {"channel": ["online"]}}),
    ("How much did the Leeds store sell?", {"filters": [{"dimension": "store", "values": ["Leeds"]}]},
     {"filters": {"store": ["Leeds"]}}),                                  # 'store' alone never triggers
])
def test_plan_repair(question, plan, expect):
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic")
    p = _plan(**plan)
    if expect == "error":
        with pytest.raises(PlanError, match="names"):
            repair_plan(p, question, sl, con)
        return
    fixed, _ = repair_plan(p, question, sl, con)
    as_sets = lambda fs: {d: set(v) for d, v in fs.items()}  # noqa: E731 - order of values does not matter
    assert as_sets({f.dimension: f.values for f in fixed.filters}) == as_sets(
        expect.get("filters", {f.dimension: f.values for f in p.filters}))
    assert fixed.breakdown == expect.get("breakdown", p.breakdown)
    assert fixed.rank == expect.get("rank", p.rank)


def test_unequal_periods_are_not_like_for_like(seed7):
    """Pilot 2: Jan-9 Dec 2011 vs all of 2010 was reported as growth."""
    db, _ = seed7
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic", db_path=db)
    plan = validate_plan(_plan(period={"start": "2025-01-01", "end": "2025-11-15"},
                               compare_to={"start": "2024-01-01", "end": "2024-12-31"}), sl)
    v = verify(con, sl, execute(con, sl, plan))[0]
    # a caveat, not a rejection (pilot 3): the direction of a change can still be clear
    assert v.label == "weak" and any("different lengths" in c.detail for c in v.checks)


def test_month_on_month_is_like_for_like(seed7):
    db, _ = seed7
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic", db_path=db)
    plan = validate_plan(_plan(period={"start": "2025-03-01", "end": "2025-03-31"},
                               compare_to={"start": "2025-02-01", "end": "2025-02-28"}), sl)
    v = verify(con, sl, execute(con, sl, plan))[0]
    assert not any("different lengths" in c.detail for c in v.checks)


def test_seasonal_drop_without_last_year_uses_peers(seed7):
    """Pilot 2: Textiles Dec 2024 -> Jan 2025 (no Dec 2023 in the data) was called unusual."""
    db, _ = seed7
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic", db_path=db)
    plan = validate_plan(_plan(intent="judgement", filters=[{"dimension": "category", "values": ["Textiles"]}],
                               period={"start": "2025-01-01", "end": "2025-01-31"},
                               compare_to={"start": "2024-12-01", "end": "2024-12-31"}), sl)
    v = verify(con, sl, execute(con, sl, plan))[0]
    assert v.label == "not_supported" and any(c.id == "V4" and c.status == "fail" for c in v.checks), v.to_dict()


def test_seasonal_window_ignores_periods_outside_data(seed7):
    """Pilot bug: reversed periods made last year's window fall outside the data, giving a fake -100%."""
    db, _ = seed7
    sl = semantic.load("synthetic")
    con = semantic.connect("synthetic", db_path=db)
    plan = validate_plan(_plan(intent="judgement", metric="order_count",
                               period={"start": "2024-04-01", "end": "2024-06-30"},
                               compare_to={"start": "2025-04-01", "end": "2025-06-30"}), sl)
    v = verify(con, sl, execute(con, sl, plan))[0]
    assert all("-100.0%" not in c.detail for c in v.checks)


# ---------------------------------------------------------------- A1 / A2 / P end to end
PLAN = {"intent": "judgement", "metric": "revenue", "breakdown": None, "versus_rest": None, "filters": [],
        "period": {"start": "2025-03-01", "end": "2025-03-31"},
        "compare_to": {"start": "2025-02-01", "end": "2025-02-28"}, "rank": None}


def run_system(cls, db, answers):
    prompts = []

    def structured(messages, schema, model=None):
        return schema.model_validate(PLAN), fake()

    def chat(messages, model=None):
        prompts.append(messages)
        return fake(answers[min(len(prompts), len(answers)) - 1])

    ans = cls("synthetic", db_path=db, chat_fn=chat, structured_fn=structured).answer("T1", "Why did sales fall in March 2025?")
    return ans, prompts


def test_p_labels_facts_and_grounds_numbers(seed7):
    db, _ = seed7
    ans, prompts = run_system(FullPipeline, db, ["Sales fell 99% because of a crisis.", "It is the usual March dip."])
    assert ans.error is None
    assert ans.verifier and ans.verifier[0]["label"] == "not_supported"
    assert "NOT SUPPORTED" in prompts[0][-1]["content"]
    assert len(prompts) == 2 and "99%" in prompts[1][-1]["content"]  # one grounding rewrite
    assert ans.answer == "It is the usual March dip."


def test_p_removes_numbers_still_ungrounded(seed7):
    db, _ = seed7
    ans, _ = run_system(FullPipeline, db, ["Sales fell 99%.", "Sales fell 98%."])
    assert ans.answer == "Sales fell [figure removed]."


def test_a1_and_a2_get_same_facts_without_labels(seed7):
    db, _ = seed7
    a1, p1 = run_system(PipelineNoVerifier, db, ["x"])
    a2, p2 = run_system(PipelineRulesAsInstructions, db, ["x"])
    assert a1.verifier is None and a2.verifier is None
    assert p1[0][-1]["content"] == p2[0][-1]["content"]          # identical facts
    assert "SUPPORTED" not in p1[0][-1]["content"]
    assert "seasonality" in p2[0][0]["content"] and "seasonality" not in p1[0][0]["content"]


def test_pilot_questions_are_not_benchmark_questions():
    for ds in ("synthetic", "retail"):
        bench = {t.lower() for _, t in load_questions(ds)}
        pilot = load_questions(ds, pilot=True)
        assert pilot and not any(t.lower() in bench for _, t in pilot)
