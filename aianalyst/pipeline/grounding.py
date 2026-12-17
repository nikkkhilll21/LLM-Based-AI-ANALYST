"""V1 - Number grounding: every number in an answer must come from the facts.

Numbers are compared by absolute value (the sign is carried by words such as "fell"),
within 0.5% or after rounding. Dates, years and small whole numbers (days, counts of
groups) are not treated as figures.
"""
from __future__ import annotations

import re

NUM_RE = re.compile(
    r"(?<![\w.])(£)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|million|mn|bn|billion|m\b|k\b)?", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SCALE = {"million": 1e6, "mn": 1e6, "m": 1e6, "bn": 1e9, "billion": 1e9, "k": 1e3}
REL_TOL = 0.005


def extract_numbers(text: str) -> list[tuple[str, float]]:
    """(raw text, value) for every figure in `text`, skipping dates, years and small integers."""
    out = []
    for m in NUM_RE.finditer(DATE_RE.sub(" ", text)):
        pound, digits, suffix = m.group(1), m.group(2).rstrip(","), (m.group(3) or "").lower()
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        value *= SCALE.get(suffix, 1)
        plain_int = not pound and not suffix and "." not in digits and "," not in digits
        if plain_int and (value <= 31 or 1900 <= value <= 2100):
            continue
        out.append((m.group(0).strip(), value))
    return out


def is_grounded(value: float, allowed: list[float]) -> bool:
    v = abs(value)
    for a in allowed:
        a = abs(a)
        if a == v or (a and abs(v / a - 1) <= REL_TOL):
            return True
        if any(round(a, d) == v for d in (0, 1, 2)):
            return True
    return False


def allowed_numbers(texts: list[str], extra: list[float] = ()) -> list[float]:
    vals = [v for t in texts for _, v in extract_numbers(t)]
    return vals + [float(x) for x in extra if x is not None]


def ungrounded(answer: str, allowed: list[float]) -> list[str]:
    return [raw for raw, v in extract_numbers(answer) if not is_grounded(v, allowed)]


def remove_numbers(answer: str, raws: list[str]) -> str:
    for raw in raws:
        answer = answer.replace(raw, "[figure removed]")
    return answer
