# FleetWatch model review

**Use FD004 for a single alert decision per engine at the current cutoff.** It detected 148 of 159 impending failures. The model trained on all four datasets detected 144. The FD004 model issued two additional false alarms across 707 engines. For an application that scores every cycle, the combined model had the highest F1.

The screenshots below show the saved report. Select any image to see it at full size. To generate your own report and CSV, follow the [setup guide](../README.md#get-started).

## One decision per engine

All 12 Airflow tasks succeeded. Reloading the five registered models reproduced all 524,485 predictions. Each used its own fitted scaler and feature selection on exactly the same four held-out test files. The label is failure within 30 cycles at the last recorded observation. The classification cutoff stayed at 0.5. We use positive-class F1 as a summary because we have no cost estimate for a missed failure versus an unnecessary review.

![Engine report showing accuracy, precision, recall and F1 for all five models across 707 engines.](screenshots/engine-summary.png)

| Training set | Accuracy | Precision | Recall | F1 | Misses | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FD004 | 91.37% | 74.75% | 93.08% | **82.91%** | 11 | 50 |
| Combined | 91.09% | 75.00% | 90.57% | 82.05% | 15 | 48 |
| FD002 | 88.12% | 73.29% | 74.21% | 73.75% | 41 | 43 |
| FD003 | 83.88% | **80.82%** | 37.11% | 50.86% | 100 | 14 |
| FD001 | 81.90% | 79.25% | 26.42% | 39.62% | 117 | 11 |

FD004 flagged 198 engines compared with 192 for the combined model. For those six extra reviews in aggregate, it detected four more failures. FD003 produced the most precise warnings but missed 100 of the 159 cases. A review team choosing by precision alone would miss most failures.

**The lead is small.** FD004 led the combined model by 0.86 percentage points of F1. The 95% paired bootstrap interval was −0.79 to +2.66 points. The comparison resampled the same engines for both models within each dataset 10,000 times. It measures test sampling uncertainty with fixed pipelines. It does not account for retraining or selecting the highest score among five candidates.

## How well did each model transfer?

![Engine scores by test file. The combined model led on FD001. Each specialist led on its own file for FD002 through FD004.](screenshots/engine-by-dataset.png)

| Test set | Engines | Highest F1 | Leading model | Combined F1 | FD004 F1 |
| --- | ---: | ---: | --- | ---: | ---: |
| FD001 | 100 | 90.20% | Combined | 90.20% | 88.46% |
| FD002 | 259 | 81.94% | FD002 | 80.28% | 80.85% |
| FD003 | 100 | 86.36% | FD003 | 85.71% | 85.71% |
| FD004 | 248 | 81.97% | FD004 | 79.31% | 81.97% |

The combined model led on FD001. On the other three files, the model trained on that file led. FD004 had the highest minimum F1 across the four files at 80.85%. Giving each file equal weight also puts FD004 slightly ahead, 84.25% versus 83.88%.

FD004 covers six operating conditions and two fault modes. FD001 and FD003 each cover one operating condition. Their low recall on FD002 and FD004 is consistent with sensitivity to changing conditions. This experiment cannot isolate the cause. One cautionary example is FD001 on FD004, where every one of its four alerts was correct but it missed 49 failures.

## Every recorded cycle

![Cycle report showing the combined model leading with 56.85% F1 across 104,897 readings.](screenshots/cycle-summary.png)

The combined model reached **56.85% cycle F1** versus 55.55% for FD004. Across 104,897 observations it generated 208 fewer false-positive cycles and missed ten more positive cycles. Consecutive alerts from one engine are correlated. These counts do not represent independent visits or work orders.

Only 2,574 cycles were positive. Predicting no failure every time would already reach 97.55% accuracy, with zero recall. That explains why FD001’s 97.60% accuracy is a poor reason to prefer it over the combined model, which detected 85.98% of positive cycles.

![Cycle scores by test file. The FD001 and FD002 models led on their own files. The combined model led on FD003 and FD004.](screenshots/cycle-by-dataset.png)

## Decision before deployment

Treat FD004 as the leading engine-level candidate and the combined model as the cycle-level candidate. Use engine-separated validation data to choose a review budget, threshold and repeated-alert policy. Check the chosen policy on new engines before deployment. The four test sets here have already informed model selection.
