# Milestone 8 - Pooled-Gating ROC Calibration (eval_tune_v2.json)

Tune set: `eval_tune_v2.json` (35 queries: 20 carried over from `eval_tune.json` + 15 new cross-grade / cross-subject / multi-part queries; NO Maths; `eval_test.json` untouched).

Evidence score: pooled max reranker (`rerank_score`) across all retrieved chunks for the raw question (single sub-query proxy; the pipeline pools identically across router sub-queries).

- answerable queries (label=accept): 31
- refusal queries  (label=reject): 4

## Score distributions

| group | n | min | max | scores |
|---|---|---|---|---|
| answerable | 31 | -6.2698 | 6.9814 | -6.270, -4.207, -3.035, -1.640, -1.271, -0.944, -0.281, 1.270, 1.496, 1.871, 2.308, 2.649, 2.829, 2.868, 2.940, 3.218, 3.252, 3.675, 4.016, 4.026, 4.141, 4.256, 4.351, 4.907, 5.390, 5.492, 5.947, 6.307, 6.609, 6.910, 6.981 |
| refusal | 4 | -8.2547 | -1.684 | -8.255, -6.981, -5.655, -1.684 |

## ROC sweep (pooled_max)

| threshold | TP | FP | FN | TN | TPR | FPR | Youden J |
|---|---|---|---|---|---|---|---|
| 6.9814 | 0 | 0 | 31 | 4 | 0.0 | 0.0 | 0.0 |
| 6.9814 | 1 | 0 | 30 | 4 | 0.0323 | 0.0 | 0.0323 |
| 6.9104 | 2 | 0 | 29 | 4 | 0.0645 | 0.0 | 0.0645 |
| 6.609 | 3 | 0 | 28 | 4 | 0.0968 | 0.0 | 0.0968 |
| 6.3074 | 4 | 0 | 27 | 4 | 0.129 | 0.0 | 0.129 |
| 5.9472 | 5 | 0 | 26 | 4 | 0.1613 | 0.0 | 0.1613 |
| 5.4925 | 6 | 0 | 25 | 4 | 0.1935 | 0.0 | 0.1935 |
| 5.3896 | 7 | 0 | 24 | 4 | 0.2258 | 0.0 | 0.2258 |
| 4.9071 | 8 | 0 | 23 | 4 | 0.2581 | 0.0 | 0.2581 |
| 4.3513 | 9 | 0 | 22 | 4 | 0.2903 | 0.0 | 0.2903 |
| 4.2565 | 10 | 0 | 21 | 4 | 0.3226 | 0.0 | 0.3226 |
| 4.1408 | 11 | 0 | 20 | 4 | 0.3548 | 0.0 | 0.3548 |
| 4.0264 | 12 | 0 | 19 | 4 | 0.3871 | 0.0 | 0.3871 |
| 4.0163 | 13 | 0 | 18 | 4 | 0.4194 | 0.0 | 0.4194 |
| 3.6747 | 14 | 0 | 17 | 4 | 0.4516 | 0.0 | 0.4516 |
| 3.252 | 15 | 0 | 16 | 4 | 0.4839 | 0.0 | 0.4839 |
| 3.2176 | 16 | 0 | 15 | 4 | 0.5161 | 0.0 | 0.5161 |
| 2.9397 | 17 | 0 | 14 | 4 | 0.5484 | 0.0 | 0.5484 |
| 2.8676 | 18 | 0 | 13 | 4 | 0.5806 | 0.0 | 0.5806 |
| 2.8285 | 19 | 0 | 12 | 4 | 0.6129 | 0.0 | 0.6129 |
| 2.6491 | 20 | 0 | 11 | 4 | 0.6452 | 0.0 | 0.6452 |
| 2.3079 | 21 | 0 | 10 | 4 | 0.6774 | 0.0 | 0.6774 |
| 1.8714 | 22 | 0 | 9 | 4 | 0.7097 | 0.0 | 0.7097 |
| 1.4961 | 23 | 0 | 8 | 4 | 0.7419 | 0.0 | 0.7419 |
| 1.2703 | 24 | 0 | 7 | 4 | 0.7742 | 0.0 | 0.7742 |
| -0.2815 | 25 | 0 | 6 | 4 | 0.8065 | 0.0 | 0.8065 |
| -0.9437 | 26 | 0 | 5 | 4 | 0.8387 | 0.0 | 0.8387 |
| -1.2708 | 27 | 0 | 4 | 4 | 0.871 | 0.0 | 0.871 |
| -1.6397 | 28 | 0 | 3 | 4 | 0.9032 | 0.0 | 0.9032 |
| -1.684 | 28 | 1 | 3 | 3 | 0.9032 | 0.25 | 0.6532 |
| -3.0346 | 29 | 1 | 2 | 3 | 0.9355 | 0.25 | 0.6855 |
| -4.2068 | 30 | 1 | 1 | 3 | 0.9677 | 0.25 | 0.7177 |
| -5.6551 | 30 | 2 | 1 | 2 | 0.9677 | 0.5 | 0.4677 |
| -6.2698 | 31 | 2 | 0 | 2 | 1.0 | 0.5 | 0.5 |
| -6.9815 | 31 | 3 | 0 | 1 | 1.0 | 0.75 | 0.25 |
| -8.2547 | 31 | 4 | 0 | 0 | 1.0 | 1.0 | 0.0 |

## Chosen thresholds

- **ACCEPT_THRESHOLD = -1.6397** (Youden J = 0.9032, TPR = 0.9032, FPR = 0.0)
- **REJECT_THRESHOLD = -6.3698** (below the weakest answerable pooled score minus a 0.1 safety margin; every answerable query scores >= REJECT)
- **borderline band = [-6.3698, -1.6397)** -> a single Gemini sufficiency check decides accept vs refuse

## Per-query pooled scores

| id | category | expect_refusal | pooled_max | pooled_top5 |
|---|---|---|---|---|
| t01 | single_book | False | -1.6397 | -3.3971 |
| t02 | single_book | False | 2.9397 | -1.8266 |
| t03 | single_book | False | 6.3074 | -4.92 |
| t04 | single_book | False | 1.4961 | 0.5775 |
| t05 | single_book | False | -6.2698 | -7.8512 |
| t06 | single_book | False | 6.9104 | 0.746 |
| t07 | formula | False | 5.4925 | 4.9718 |
| t08 | formula | False | 4.3513 | 2.0501 |
| t09 | formula | False | 5.9472 | 1.7598 |
| t10 | cross_grade | False | -0.9437 | -3.5127 |
| t11 | cross_grade | False | 4.0264 | 1.7812 |
| t12 | cross_grade | False | -0.2815 | -3.1561 |
| t13 | cross_subject | False | 5.3896 | 3.4583 |
| t14 | cross_subject | False | 3.6747 | 1.8139 |
| t15 | cross_subject | False | -1.2708 | -2.4323 |
| t16 | follow_up | False | 2.8285 | 0.4523 |
| t17 | follow_up | False | 6.9814 | 1.0879 |
| t18 | follow_up | False | 3.2176 | 0.8778 |
| t19 | refusal | True | -5.6551 | -6.3169 |
| t20 | refusal | True | -1.684 | -4.1757 |
| t21 | cross_grade | False | 2.3079 | 1.1361 |
| t22 | cross_grade | False | 4.1408 | 1.9736 |
| t23 | cross_grade | False | 1.2703 | -1.732 |
| t24 | cross_grade | False | -3.0346 | -3.9721 |
| t25 | cross_grade | False | 4.0163 | 1.3413 |
| t26 | cross_grade | False | 6.609 | 3.4982 |
| t27 | cross_subject | False | 2.8676 | -2.2295 |
| t28 | cross_subject | False | 1.8714 | -2.1463 |
| t29 | cross_subject | False | 3.252 | -1.6577 |
| t30 | cross_subject | False | 4.2565 | 0.858 |
| t31 | cross_subject | False | -4.2068 | -5.6217 |
| t32 | multi_part | False | 4.9071 | 4.2711 |
| t33 | multi_part | False | 2.6491 | -2.8017 |
| t34 | refusal | True | -6.9815 | -8.3368 |
| t35 | refusal | True | -8.2547 | -8.5134 |
