"""Component 5 - Narrator: facts -> a plain-English answer.

Three variants, one per condition:
  A1 - facts only, no labels, no grounding check
  A2 - facts plus the nine verifier rules as written instructions; no code checks
  P  - facts with verifier labels and reasons; numbers grounded (V1), one rewrite allowed
"""
from __future__ import annotations

from aianalyst.pipeline import grounding
from aianalyst.pipeline.executor import Execution
from aianalyst.pipeline.verifier import Verified

BASE = ("You are a business analyst answering a small-business owner's question. Answer in plain "
        "English in at most 120 words. Money amounts are in {currency}. Copy numbers exactly as they "
        "appear in the facts and do not calculate new ones.")

A2_RULES = """Before drawing any conclusion, apply these rules yourself:
1. Use only numbers that appear in the facts.
2. If a figure rests on fewer than 30 orders, say it may be due to chance; with fewer than 10, draw no conclusion.
3. A difference between two groups may be chance; only call it real if it is clearly larger than normal variation.
4. A change between periods may be normal variation; compare it with typical changes before calling it unusual.
5. Before calling a change unusual, consider whether the same change happens every year (seasonality).
6. A difference between groups may come from a different mix (for example of product categories); consider this before concluding.
7. Consider whether a single very large order could explain a total or a change.
8. Check whether the period is complete and whether data might be missing.
9. When picking the best or worst of many groups, remember that one is always top or bottom by chance."""

P_RULES = """Each fact carries a label from statistical checks that have already been run on the data:
- SUPPORTED: state it as a finding.
- WEAK EVIDENCE: state the figure together with the caveat given.
- NOT SUPPORTED: never present it as a finding or as something unusual; instead explain the reason given (for example a seasonal pattern, chance, a small sample, missing data or a mix effect).
Do not add explanations the facts do not give. Write naturally: never mention the labels themselves
(do not write "supported", "not supported" or "weak evidence"), just say what the owner should take from it."""

LABELS = {"supported": "SUPPORTED", "weak": "WEAK EVIDENCE", "not_supported": "NOT SUPPORTED"}


def facts_block(ex: Execution, verified: list[Verified] | None = None) -> str:
    lines = []
    if verified is None:
        lines = [f"- {f.text}" for f in ex.facts]
    else:
        for v in verified:
            line = f"- [{LABELS[v.label]}] {v.fact.text}"
            if v.reasons:
                line += " | " + "; ".join(r.split(": ", 1)[1] for r in v.reasons)
            lines.append(line)
    lines += [f"- Note: {n}" for n in ex.notes]
    return "\n".join(lines)


def narrate(variant: str, question: str, ex: Execution, verified: list[Verified] | None,
            chat_fn, model: str, currency: str, record) -> str:
    system = BASE.format(currency=currency)
    if variant == "A2":
        system += "\n\n" + A2_RULES
    if variant == "P":
        system += "\n\n" + P_RULES
    facts = facts_block(ex, verified if variant == "P" else None)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {question}\n\nFacts from the data:\n{facts}"}]
    res = chat_fn(messages, model=model)
    record(res, "narrate")
    text = res.text.strip()
    if variant != "P":
        return text

    # V1 grounding: one rewrite, then remove whatever is still ungrounded.
    allowed = grounding.allowed_numbers([facts])
    bad = grounding.ungrounded(text, allowed)
    if bad:
        messages = messages + [{"role": "assistant", "content": text},
                     {"role": "user", "content": f"These numbers are not in the facts: {', '.join(bad)}. "
                                                 "Rewrite the answer using only numbers that appear in the facts."}]
        res = chat_fn(messages, model=model)
        record(res, "narrate_retry")
        text = res.text.strip()
        bad = grounding.ungrounded(text, allowed)
        if bad:
            text = grounding.remove_numbers(text, bad)
    return text
