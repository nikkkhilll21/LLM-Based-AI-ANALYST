"""Checks the local model works end to end: plain text, structured JSON, and speed.

    .\\.venv\\Scripts\\python.exe scripts\\smoke_test_llm.py [model]
"""
import sys
from typing import Literal

from pydantic import BaseModel

sys.path.insert(0, ".")
from aianalyst.llm import DEFAULT_MODEL, chat, chat_structured  # noqa: E402


class MiniPlan(BaseModel):
    """A cut-down analysis plan, just to test structured output."""
    metric: Literal["revenue", "order_count", "average_order_value"]
    group_by: list[Literal["region", "channel", "category", "store", "sales_rep", "month"]]
    filters: dict[str, str]
    period_start: str
    period_end: str
    analysis_type: Literal["lookup", "comparison", "trend", "diagnostic"]


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    print(f"model: {model}")

    res = chat([{"role": "user", "content": "In one sentence, what is average order value?"}], model=model)
    print(f"\n[text] {res.text.strip()}")
    print(f"  {res.output_tokens} tokens in {res.seconds:.1f}s ({res.tokens_per_second:.1f} tok/s incl. load)")

    question = "How did revenue in the South region change between May and June 2025?"
    messages = [
        {"role": "system", "content": "You translate business questions into an analysis plan. "
                                      "Dates are ISO (YYYY-MM-DD). Use only the allowed values."},
        {"role": "user", "content": question},
    ]
    plan, res = chat_structured(messages, MiniPlan, model=model)
    print(f"\n[json] question: {question}")
    print(f"  plan: {plan.model_dump()}")
    print(f"  {res.prompt_tokens} prompt + {res.output_tokens} output tokens in {res.seconds:.1f}s "
          f"({res.tokens_per_second:.1f} tok/s)")


if __name__ == "__main__":
    main()
