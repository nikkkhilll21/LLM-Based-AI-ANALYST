# Results

1000 answers scored (100 questions). Ratings filled for 470 of 470 answers that need one.

## Summary by system and model

| system | model | answers | m1_correct | m1_correct_n | m1_correct_ci | m2_hallucinated | m2_hallucinated_n | m2_hallucinated_ci | m3_spurious | m3_spurious_n | m3_spurious_ci | m4_recall | m4_recall_n | m4_false_alarm | m4_false_alarm_n | m5_exec_ok | m5_exec_ok_n | m6_seconds_median | m6_seconds_mean | m6_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | qwen3:4b-instruct | 100 | 0.1 | 100 | 0.050 to 0.160 | 0.6 | 100 | 0.500 to 0.700 | 0.621 | 29 | 0.448 to 0.793 | 0.103 | 29 | 0.171 | 70 |  | 0 | 1.9 | 2.0 | 3978 |
| B1 | qwen3:4b-instruct | 100 | 0.35 | 100 | 0.260 to 0.440 | 0.04 | 100 | 0.010 to 0.080 | 0.69 | 29 | 0.517 to 0.862 | 0.103 | 29 | 0.086 | 70 | 0.96 | 100 | 4.6 | 21.7 | 1512 |
| A1 | qwen3:4b-instruct | 100 | 0.52 | 100 | 0.420 to 0.620 | 0.04 | 100 | 0.010 to 0.080 | 0.379 | 29 | 0.207 to 0.552 | 0.172 | 29 | 0.057 | 70 | 0.92 | 100 | 3.8 | 3.9 | 1820 |
| A2 | qwen3:4b-instruct | 100 | 0.59 | 100 | 0.500 to 0.690 | 0.05 | 100 | 0.010 to 0.100 | 0.276 | 29 | 0.138 to 0.448 | 0.483 | 29 | 0.5 | 70 | 0.92 | 100 | 4.5 | 4.6 | 2040 |
| P | qwen3:4b-instruct | 100 | 0.57 | 100 | 0.480 to 0.660 | 0.0 | 100 | 0.000 to 0.000 | 0.241 | 29 | 0.103 to 0.414 | 0.483 | 29 | 0.114 | 70 | 0.92 | 100 | 4.5 | 4.7 | 2017 |
| B0 | qwen3:8b | 100 | 0.12 | 100 | 0.060 to 0.190 | 0.81 | 100 | 0.730 to 0.880 | 0.69 | 29 | 0.517 to 0.862 | 0.138 | 29 | 0.057 | 70 |  | 0 | 1.4 | 1.7 | 3933 |
| B1 | qwen3:8b | 100 | 0.4 | 100 | 0.300 to 0.490 | 0.05 | 100 | 0.010 to 0.100 | 0.517 | 29 | 0.345 to 0.690 | 0.138 | 29 | 0.1 | 70 | 0.9 | 100 | 7.9 | 37.6 | 1758 |
| A1 | qwen3:8b | 100 | 0.54 | 100 | 0.440 to 0.640 | 0.03 | 100 | 0.000 to 0.070 | 0.621 | 29 | 0.448 to 0.793 | 0.069 | 29 | 0.043 | 70 | 0.97 | 100 | 5.4 | 5.5 | 1700 |
| A2 | qwen3:8b | 100 | 0.59 | 100 | 0.490 to 0.690 | 0.04 | 100 | 0.010 to 0.080 | 0.379 | 29 | 0.207 to 0.552 | 0.241 | 29 | 0.329 | 70 | 0.97 | 100 | 6.3 | 6.0 | 1907 |
| P | qwen3:8b | 100 | 0.62 | 100 | 0.530 to 0.710 | 0.0 | 100 | 0.000 to 0.000 | 0.276 | 29 | 0.138 to 0.448 | 0.586 | 29 | 0.171 | 70 | 0.97 | 100 | 6.5 | 6.8 | 1989 |

## Hypothesis tests (exact McNemar, Holm-corrected)

n10 = pairs where the first condition scores 1 and the second 0; n01 the reverse. For M2 and M3 a 1 is bad, for M1 a 1 is good. diff_ci95 is a paired bootstrap interval of the difference. H3 is one-sided as pre-specified: alternative 'less' asks whether P (small) is worse than B1 (medium); a large p means no evidence that it is worse, and the interval shows how much worse it could plausibly be.

| hypothesis | outcome | a | b | alternative | pairs | rate_a | rate_b | n10 | n01 | p | diff_a_minus_b | diff_ci95 | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | M1 accuracy | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | two-sided | 100 | 0.52 | 0.35 | 29 | 12 | 0.0115 | 0.17 | 0.050 to 0.290 | 0.1266 |
| H1 | M2 hallucinated numbers | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | two-sided | 100 | 0.04 | 0.04 | 4 | 4 | 1.0 | 0.0 | -0.060 to 0.060 | 1.0 |
| H2a | M3 spurious claims (traps) | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | two-sided | 29 | 0.241 | 0.379 | 1 | 5 | 0.2188 | -0.138 | -0.310 to 0.000 | 1.0 |
| H2a | M4 false alarms (normal questions) | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | two-sided | 70 | 0.114 | 0.057 | 6 | 2 | 0.2891 | 0.057 | -0.014 to 0.143 | 1.0 |
| H2b | M3 spurious claims (traps) | P (qwen3:4b-instruct) | A2 (qwen3:4b-instruct) | two-sided | 29 | 0.241 | 0.276 | 3 | 4 | 1.0 | -0.034 | -0.207 to 0.138 | 1.0 |
| H1 | M1 accuracy | A1 (qwen3:8b) | B1 (qwen3:8b) | two-sided | 100 | 0.54 | 0.4 | 23 | 9 | 0.0201 | 0.14 | 0.030 to 0.250 | 0.1806 |
| H1 | M2 hallucinated numbers | A1 (qwen3:8b) | B1 (qwen3:8b) | two-sided | 100 | 0.03 | 0.05 | 2 | 4 | 0.6875 | -0.02 | -0.070 to 0.030 | 1.0 |
| H2a | M3 spurious claims (traps) | P (qwen3:8b) | A1 (qwen3:8b) | two-sided | 29 | 0.276 | 0.621 | 2 | 12 | 0.0129 | -0.345 | -0.552 to -0.138 | 0.1294 |
| H2a | M4 false alarms (normal questions) | P (qwen3:8b) | A1 (qwen3:8b) | two-sided | 70 | 0.171 | 0.043 | 11 | 2 | 0.0225 | 0.129 | 0.029 to 0.229 | 0.1806 |
| H2b | M3 spurious claims (traps) | P (qwen3:8b) | A2 (qwen3:8b) | two-sided | 29 | 0.276 | 0.379 | 3 | 6 | 0.5078 | -0.103 | -0.310 to 0.103 | 1.0 |
| H3 | M1 accuracy, P small vs B1 medium | P (qwen3:4b-instruct) | B1 (qwen3:8b) | less | 100 | 0.57 | 0.4 | 30 | 13 | 0.9973 | 0.17 | 0.040 to 0.290 | 1.0 |

## Accuracy by dataset

| model | system | retail | synthetic |
|---|---|---|---|
| qwen3:4b-instruct | B0 | 0.1 | 0.1 |
| qwen3:4b-instruct | B1 | 0.125 | 0.5 |
| qwen3:4b-instruct | A1 | 0.55 | 0.5 |
| qwen3:4b-instruct | A2 | 0.625 | 0.567 |
| qwen3:4b-instruct | P | 0.575 | 0.567 |
| qwen3:8b | B0 | 0.05 | 0.167 |
| qwen3:8b | B1 | 0.275 | 0.483 |
| qwen3:8b | A1 | 0.5 | 0.567 |
| qwen3:8b | A2 | 0.5 | 0.65 |
| qwen3:8b | P | 0.55 | 0.667 |

## Accuracy by question category

| model | system | comparison | diagnostic | lookup | trap | trend |
|---|---|---|---|---|---|---|
| qwen3:4b-instruct | B0 | 0.05 | 0.071 | 0.0 | 0.233 | 0.056 |
| qwen3:4b-instruct | B1 | 0.3 | 0.286 | 0.667 | 0.233 | 0.333 |
| qwen3:4b-instruct | A1 | 0.75 | 0.214 | 0.778 | 0.333 | 0.556 |
| qwen3:4b-instruct | A2 | 0.8 | 0.214 | 0.778 | 0.533 | 0.556 |
| qwen3:4b-instruct | P | 0.8 | 0.214 | 0.722 | 0.533 | 0.5 |
| qwen3:8b | B0 | 0.15 | 0.214 | 0.0 | 0.2 | 0.0 |
| qwen3:8b | B1 | 0.5 | 0.286 | 0.667 | 0.267 | 0.333 |
| qwen3:8b | A1 | 0.75 | 0.286 | 0.833 | 0.233 | 0.722 |
| qwen3:8b | A2 | 0.9 | 0.286 | 0.833 | 0.367 | 0.611 |
| qwen3:8b | P | 0.8 | 0.286 | 0.667 | 0.567 | 0.722 |

## Robustness to the marks (29 contradictory rows at first, 0 after the recheck)

| variant | hypothesis | a | b | pairs | rate_a | rate_b | p | p_holm | diff_ci95 |
|---|---|---|---|---|---|---|---|---|---|
| final marks | H1 | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | 100 | 0.52 | 0.35 | 0.0115 | 0.1266 | 0.050 to 0.290 |
| final marks | H2a | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | 29 | 0.241 | 0.379 | 0.2188 | 1.0 | -0.310 to 0.000 |
| final marks | H2b | P (qwen3:4b-instruct) | A2 (qwen3:4b-instruct) | 29 | 0.241 | 0.276 | 1.0 | 1.0 | -0.207 to 0.138 |
| final marks | H1 | A1 (qwen3:8b) | B1 (qwen3:8b) | 100 | 0.54 | 0.4 | 0.0201 | 0.1806 | 0.030 to 0.250 |
| final marks | H2a | P (qwen3:8b) | A1 (qwen3:8b) | 29 | 0.276 | 0.621 | 0.0129 | 0.1294 | -0.552 to -0.138 |
| final marks | H2b | P (qwen3:8b) | A2 (qwen3:8b) | 29 | 0.276 | 0.379 | 0.5078 | 1.0 | -0.310 to 0.103 |
| final marks | H3 | P (qwen3:4b-instruct) | B1 (qwen3:8b) | 100 | 0.57 | 0.4 | 0.9973 | 1.0 | 0.040 to 0.290 |
| first marks | H1 | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | 100 | 0.52 | 0.35 | 0.0115 | 0.1151 | 0.050 to 0.290 |
| first marks | H2a | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | 29 | 0.31 | 0.448 | 0.3438 | 1.0 | -0.345 to 0.069 |
| first marks | H2b | P (qwen3:4b-instruct) | A2 (qwen3:4b-instruct) | 29 | 0.31 | 0.345 | 1.0 | 1.0 | -0.241 to 0.172 |
| first marks | H1 | A1 (qwen3:8b) | B1 (qwen3:8b) | 100 | 0.54 | 0.42 | 0.0501 | 0.4008 | 0.010 to 0.230 |
| first marks | H2a | P (qwen3:8b) | A1 (qwen3:8b) | 29 | 0.31 | 0.724 | 0.0018 | 0.0201 | -0.621 to -0.207 |
| first marks | H2b | P (qwen3:8b) | A2 (qwen3:8b) | 29 | 0.31 | 0.517 | 0.146 | 1.0 | -0.414 to 0.000 |
| first marks | H3 | P (qwen3:4b-instruct) | B1 (qwen3:8b) | 100 | 0.57 | 0.42 | 0.9931 | 1.0 | 0.020 to 0.280 |
| first marks, contradictory rows left out | H1 | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | 95 | 0.526 | 0.347 | 0.0095 | 0.0948 | 0.053 to 0.305 |
| first marks, contradictory rows left out | H2a | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | 25 | 0.28 | 0.44 | 0.2188 | 1.0 | -0.360 to 0.000 |
| first marks, contradictory rows left out | H2b | P (qwen3:4b-instruct) | A2 (qwen3:4b-instruct) | 25 | 0.24 | 0.32 | 0.6875 | 1.0 | -0.280 to 0.120 |
| first marks, contradictory rows left out | H1 | A1 (qwen3:8b) | B1 (qwen3:8b) | 93 | 0.538 | 0.387 | 0.0161 | 0.1451 | 0.043 to 0.258 |
| first marks, contradictory rows left out | H2a | P (qwen3:8b) | A1 (qwen3:8b) | 23 | 0.217 | 0.652 | 0.0063 | 0.0698 | -0.652 to -0.217 |
| first marks, contradictory rows left out | H2b | P (qwen3:8b) | A2 (qwen3:8b) | 22 | 0.273 | 0.409 | 0.4531 | 1.0 | -0.364 to 0.091 |
| first marks, contradictory rows left out | H3 | P (qwen3:4b-instruct) | B1 (qwen3:8b) | 92 | 0.576 | 0.38 | 0.9989 | 1.0 | 0.065 to 0.326 |
| final marks, right reason required | H1 | A1 (qwen3:4b-instruct) | B1 (qwen3:4b-instruct) | 100 | 0.46 | 0.31 | 0.0167 | 0.1667 | 0.040 to 0.260 |
| final marks, right reason required | H2a | P (qwen3:4b-instruct) | A1 (qwen3:4b-instruct) | 29 | 0.241 | 0.379 | 0.2188 | 1.0 | -0.310 to 0.000 |
| final marks, right reason required | H2b | P (qwen3:4b-instruct) | A2 (qwen3:4b-instruct) | 29 | 0.241 | 0.276 | 1.0 | 1.0 | -0.207 to 0.138 |
| final marks, right reason required | H1 | A1 (qwen3:8b) | B1 (qwen3:8b) | 100 | 0.47 | 0.34 | 0.0192 | 0.1724 | 0.030 to 0.230 |
| final marks, right reason required | H2a | P (qwen3:8b) | A1 (qwen3:8b) | 29 | 0.276 | 0.621 | 0.0129 | 0.1423 | -0.552 to -0.138 |
| final marks, right reason required | H2b | P (qwen3:8b) | A2 (qwen3:8b) | 29 | 0.276 | 0.379 | 0.5078 | 1.0 | -0.310 to 0.103 |
| final marks, right reason required | H3 | P (qwen3:4b-instruct) | B1 (qwen3:8b) | 100 | 0.55 | 0.34 | 0.9997 | 1.0 | 0.090 to 0.330 |

## Agreement between the two raters (first marks)

| column | items | agreement | kappa | rate_rater1 | rate_rater2 |
|---|---|---|---|---|---|
| conclusion_correct | 94 | 0.787 | 0.541 | 0.426 | 0.255 |
| right_reason | 63 | 0.889 | 0.703 | 0.286 | 0.206 |
| spurious_claim | 55 | 0.727 | 0.463 | 0.527 | 0.364 |
| unneeded_caveat | 39 | 0.769 | 0.354 | 0.308 | 0.128 |

## Agreement after the author's recheck

| column | items | agreement | kappa | rate_rater1 | rate_rater2 |
|---|---|---|---|---|---|
| conclusion_correct | 94 | 0.798 | 0.569 | 0.436 | 0.255 |
| right_reason | 63 | 0.889 | 0.703 | 0.286 | 0.206 |
| spurious_claim | 55 | 0.745 | 0.473 | 0.436 | 0.364 |
| unneeded_caveat | 39 | 0.769 | 0.354 | 0.308 | 0.128 |
