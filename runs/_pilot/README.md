# Pilot runs (not experiment results)

Smoke-test answers from 26 Nov 2026, produced with an earlier version of the code on
three benchmark questions (S001, S041, R033) with qwen3:4b-instruct on the development laptop.
They are kept as worked examples only and must not be scored or reported as results.

- S001 (B1): correct revenue (3,952,177.50) but labelled "$" - led to stating the currency in prompts.
- S041 (B1): failed because the model double-escaped line breaks inside JSON - led to the
  whitespace fix in `sqlexec.clean_sql` (a harness bug, applied to all systems alike).
- R033 (B1): the model inverted the net-revenue filter, got -212,340 and invented an
  explanation ("you lost money"). A genuine baseline failure and a good example for the thesis.
- B0 on S001 was stopped after 30+ minutes: the 8 GB laptop ran out of memory and swapped.

Further prompt and code checks use separate pilot questions, not benchmark questions.
