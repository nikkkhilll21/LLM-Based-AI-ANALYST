"""Hand-written plans for each planted effect type, run against a synthetic dataset generated
with seed 7 (NOT the benchmark's seed 42), so the verifier is checked without touching the
frozen benchmark data. Each case: (name, plan dict, expected label of the main fact,
check id that should fail or None). The main fact is the comparison when there is one."""
from __future__ import annotations


def main_fact(verified: list):
    """The fact a judgement is about: a two-group difference if present, else the first fact."""
    return next((v for v in verified if v.fact.kind == "difference"), verified[0])


def cases(manifest: dict) -> list[tuple]:
    e4 = manifest["effects"]["E4"]
    e4_month, e4_prev = e4["target_month"], e4["previous_month"]

    def month(ym: str) -> dict:
        import calendar
        y, m = map(int, ym.split("-"))
        return {"start": f"{ym}-01", "end": f"{ym}-{calendar.monthrange(y, m)[1]:02d}"}

    base = {"versus_rest": None, "filters": [], "compare_to": None, "rank": None, "breakdown": None}
    return [
        ("E1 seasonal March dip", {**base, "intent": "judgement", "metric": "revenue",
                                   "period": month("2025-03"), "compare_to": month("2025-02")}, "not_supported", "V5"),
        ("E2 real South promotion", {**base, "intent": "judgement", "metric": "revenue",
                                     "filters": [{"dimension": "region", "values": ["South"]}],
                                     "period": month("2025-06"), "compare_to": month("2025-05")}, "supported", None),
        ("E3 Simpson's paradox", {**base, "intent": "judgement", "metric": "average_order_value", "breakdown": "channel",
                                  "period": {"start": "2025-01-01", "end": "2025-12-31"}}, "not_supported", "V6"),
        ("E4 small outlet store", {**base, "intent": "judgement", "metric": "revenue",
                                   "filters": [{"dimension": "store", "values": ["Leeds Outlet"]}],
                                   "period": month(e4_month), "compare_to": month(e4_prev)}, "not_supported", "V4"),
        ("E5 one large order", {**base, "intent": "judgement", "metric": "revenue",
                                "filters": [{"dimension": "region", "values": ["East"]}],
                                "period": month("2025-10"), "compare_to": month("2025-09")}, "caveat", "V7"),
        ("E6 missing records", {**base, "intent": "judgement", "metric": "revenue",
                                "filters": [{"dimension": "region", "values": ["West"]}],
                                "period": month("2025-08"), "compare_to": month("2025-07")}, "not_supported", "V8"),
        ("E7 equal sales reps", {**base, "intent": "judgement", "metric": "revenue", "breakdown": "sales_rep",
                                 "rank": "bottom", "period": {"start": "2025-01-01", "end": "2025-12-31"}},
         "not_supported", "V9"),
        ("E8 real category decline", {**base, "intent": "judgement", "metric": "revenue",
                                      "filters": [{"dimension": "category", "values": ["Home Fragrance"]}],
                                      "period": {"start": "2025-11-01", "end": "2025-12-31"},
                                      "compare_to": {"start": "2024-11-01", "end": "2024-12-31"}}, "supported", None),
        ("real trade-customer difference", {**base, "intent": "judgement", "metric": "average_order_value",
                                            "breakdown": "segment", "versus_rest": "Trade",
                                            "period": {"start": "2025-01-01", "end": "2025-12-31"}}, "supported", None),
        ("plain fact", {**base, "intent": "fact", "metric": "revenue",
                        "period": {"start": "2025-01-01", "end": "2025-12-31"}}, "supported", None),
    ]
