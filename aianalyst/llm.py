"""Thin wrapper around a local Ollama model.

All experiment conditions call the model through `chat`, so settings
(temperature 0, fixed seed, context size, thinking off) are identical everywhere
and every call reports its token counts and latency for the M6 cost metric.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

import ollama
from pydantic import BaseModel

DEFAULT_MODEL = os.environ.get("AIANALYST_MODEL", "qwen3:4b-instruct")
DEFAULT_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}

# Thinking-variant models can leak their reasoning into the answer, ending with </think>.
_THINK_RE = re.compile(r"^.*?</think>\s*", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Drop any leaked reasoning trace so only the final answer is kept and scored."""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return _THINK_RE.sub("", text).strip()


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    output_tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.seconds if self.seconds else 0.0


def chat(messages: list[dict], model: str | None = None, schema: type[BaseModel] | None = None,
         options: dict | None = None) -> LLMResult:
    """One chat call. With `schema`, the output is constrained to that Pydantic model's JSON schema."""
    model = model or DEFAULT_MODEL
    start = time.perf_counter()
    resp = ollama.chat(
        model=model,
        messages=messages,
        format=schema.model_json_schema() if schema else None,
        options={**DEFAULT_OPTIONS, **(options or {})},
        think=False,  # reasoning traces add minutes per call on CPU and are not evaluated
    )
    return LLMResult(
        text=strip_reasoning(resp.message.content),
        model=model,
        prompt_tokens=resp.prompt_eval_count or 0,
        output_tokens=resp.eval_count or 0,
        seconds=time.perf_counter() - start,
    )


def chat_structured(messages: list[dict], schema: type[BaseModel], model: str | None = None,
                    retries: int = 2) -> tuple[BaseModel, LLMResult]:
    """Ask for JSON matching `schema`; re-ask up to `retries` times if it fails validation."""
    last_error = None
    for _ in range(retries + 1):
        res = chat(messages, model=model, schema=schema)
        try:
            return schema.model_validate(json.loads(res.text)), res
        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            messages = messages + [
                {"role": "assistant", "content": res.text},
                {"role": "user", "content": f"That output was invalid: {e}. Return only valid JSON for the schema."},
            ]
    raise ValueError(f"No valid output after {retries + 1} attempts: {last_error}")
