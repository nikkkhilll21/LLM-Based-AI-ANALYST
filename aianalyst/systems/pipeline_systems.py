"""A1, A2 and P: the thesis pipeline with and without the verifier.

  A1 - planner -> executor -> narrator (no verifier, no grounding)
  A2 - as A1, with the nine verifier rules given to the narrator as instructions
  P  - planner -> executor -> verifier -> narrator with grounding (the full design)

All three share the planner and executor, so they receive identical facts.
"""
from __future__ import annotations

from pathlib import Path

from aianalyst import semantic
from aianalyst.pipeline.executor import execute
from aianalyst.pipeline.narrator import narrate
from aianalyst.pipeline.plan import PlanError, make_plan
from aianalyst.pipeline.verifier import verify
from aianalyst.systems.b1_text_to_sql import currency_name
from aianalyst.systems.base import Answer, System

PLAN_ATTEMPTS = 2  # a plan that does not fit the data is re-requested once, with the reason


class PipelineSystem(System):
    name = "P"
    variant = "P"

    def __init__(self, dataset: str, model: str | None = None, db_path: Path | None = None, **kw):
        super().__init__(dataset, model, **kw)
        self.db_path = db_path

    def _answer(self, ans: Answer) -> None:
        sl = semantic.load(self.dataset)
        con = semantic.connect(self.dataset, db_path=self.db_path)
        try:
            ex, last_error, history, rejected = None, None, [], []
            for attempt in range(1, PLAN_ATTEMPTS + 1):
                plan_json = None
                try:
                    plan, res, repairs = make_plan(ans.question, sl, con, self.structured, self.model, history)
                    ans.record(res, f"plan_attempt_{attempt}")
                    plan_json = plan.model_dump_json()
                    ans.plan = {**plan.model_dump(), "repairs": repairs, "rejected": rejected}
                    ex = execute(con, sl, plan)
                    break
                except PlanError as e:
                    last_error = str(e)
                    if getattr(e, "llm_result", None) is not None:  # rejected before execution: still costed
                        ans.record(e.llm_result, f"plan_attempt_{attempt}_rejected")
                    plan_json = getattr(e, "plan_json", None) or plan_json
                    rejected.append({"plan": plan_json, "reason": last_error})
                    if plan_json:  # show the model its own plan and why it was rejected
                        history = history + [
                            {"role": "assistant", "content": plan_json},
                            {"role": "user", "content": f"That plan cannot be used: {e}. Return a corrected plan."}]
            if ex is None:
                ans.plan = {"rejected": rejected}
                ans.error = f"PlanError: {last_error}"
                ans.answer = "I could not answer this question from the data."
                return
            ans.sql = ex.sql
            ans.result_preview = "\n".join([f.text for f in ex.facts] + ex.notes)
            verified = None
            if self.variant == "P":
                verified = verify(con, sl, ex)
                ans.verifier = [v.to_dict() for v in verified]
            ans.answer = narrate(self.variant, ans.question, ex, verified, self.chat, self.model,
                                 currency_name(self.dataset), ans.record)
        finally:
            con.close()


class PipelineNoVerifier(PipelineSystem):
    name = variant = "A1"


class PipelineRulesAsInstructions(PipelineSystem):
    name = variant = "A2"


class FullPipeline(PipelineSystem):
    name = variant = "P"
