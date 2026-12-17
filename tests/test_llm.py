from aianalyst.llm import strip_reasoning


def test_strips_tagged_reasoning():
    assert strip_reasoning("<think>hmm, let me see</think>\n\nAOV is revenue / orders.") == "AOV is revenue / orders."


def test_strips_untagged_leak_ending_in_close_tag():
    assert strip_reasoning("Okay, the user asks...\n</think>\n\nAOV is revenue / orders.") == "AOV is revenue / orders."


def test_leaves_clean_answer_alone():
    assert strip_reasoning("AOV is revenue / orders.") == "AOV is revenue / orders."
