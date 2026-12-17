"""Shared answer record and base class for every system under test."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from aianalyst import llm as llm_mod
from aianalyst.llm import LLMResult


@dataclass
class Answer:
    question_id: str
    dataset: str
    system: str
    model: str
    question: str
    answer: str = ""
    sql: str | None = None
    plan: dict | None = None
    result_preview: str | None = None
    verifier: list | None = None
    error: str | None = None
    llm_calls: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def record(self, res: LLMResult, step: str) -> None:
        self.llm_calls.append({"step": step, "prompt_tokens": res.prompt_tokens,
                               "output_tokens": res.output_tokens, "seconds": round(res.seconds, 2)})

    def to_dict(self) -> dict:
        return asdict(self)


class System:
    """A system answers one question at a time. LLM functions are injectable for tests."""

    name = "base"

    def __init__(self, dataset: str, model: str | None = None,
                 chat_fn=llm_mod.chat, structured_fn=llm_mod.chat_structured):
        self.dataset = dataset
        self.model = model or llm_mod.DEFAULT_MODEL
        self.chat = chat_fn
        self.structured = structured_fn

    def answer(self, question_id: str, question: str) -> Answer:
        ans = Answer(question_id, self.dataset, self.name, self.model, question)
        start = time.perf_counter()
        try:
            self._answer(ans)
        except Exception as e:  # noqa: BLE001 - a crash is a result to log, not a reason to stop the run
            ans.error = f"{type(e).__name__}: {e}"
        ans.seconds = round(time.perf_counter() - start, 2)
        return ans

    def _answer(self, ans: Answer) -> None:
        raise NotImplementedError
