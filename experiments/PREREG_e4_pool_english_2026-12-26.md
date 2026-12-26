# Pre-registration: does the voted pool add anything to gold and ADA data in English? (E4, 2026-12-26)

Status: written before any run of the new arm. Preparation approved by the author on 2026-12-26; the runs wait for a separate go. Nothing below
may be changed after the first new run starts; a change before that is logged in notes/DEVIATIONS.md.

## Question
The student of the proposed method learns from gold data, the voted pool and ADA joined reviews. On ACOS, does the pool raise the test quad F1
over gold and ADA data alone?

## Arms
| arm | training data | runs |
|---|---|---|
| with pool | gold + voted pool + ADA joint | `outputs/cv_<d>_v2/seed_<s>`, 18 per dataset, exist, not repeated |
| without pool | gold + ADA joint | `outputs/e4_<d>_ada/seed_<s>`, 18 per dataset, new |

Datasets: ACOS Restaurant and ACOS Laptop. Seeds: 42 123 2024 7 99 11 13 17 19 23 29 31 37 41 43 47 53 59, those of the existing arm.
Everything else is equal: T5-base, quads of the target in text order, batch 8 x 2, learning rate 1e-4, up to 20 epochs with patience 5 on dev,
Tesla T4, transformers 4.57.6. The commands differ only in the pool file and the output folder.

## Test
Primary: with minus without per dataset, two-sided Welch test on the 18 test quad F1 scores, Holm over the 2 datasets, 95 % interval.
Descriptive only: precision and recall; without pool minus the unaugmented model and minus Copy (18 seeds each); text order against gold order
for gold + ADA (5 common seeds, `al_<d>_ada_joint`); optimiser steps of the two arms.
Script: `experiments/e4_analysis.py`. It scores nothing until all 36 new runs are in and the audit is clean; the new test scores are read once.

## What will be written, fixed now
- With pool better after Holm: the pool adds to gold and ADA data on that dataset, with the difference and the interval.
- Without pool better after Holm: the pool lowers F1 there; said with the same prominence, and the paper says that gold and ADA data are enough.
- Neither: a gain of the pool over gold and ADA data was not detected; the interval is given. This is not evidence that the pool adds nothing.
The result is reported in every case. No seed, arm or dataset is added after it is seen.

## Known limits, stated now
- The scores of the arm with the pool were read before this plan. An earlier, smaller comparison is also known: five seeds without the pool, with
  the quads in gold order, gave with minus without +1.44 [-0.71, 3.59] on Restaurant and +0.07 [-2.07, 2.22] on Laptop. Those runs differ from
  the new arm in quad order and are not pooled with it.
- Power: with the standard deviations of the existing arm (0.98 and 0.67 F1) in both arms, 80 % power needs a difference of 0.94 / 0.64 F1 without
  correction and 1.04 / 0.71 at the first Holm step.
- The arm with the pool has more examples and so more optimiser steps (15,155 against 4,178 examples on Restaurant, 30,085 against 12,131 on
  Laptop). A gain can come from the content of the pool or from longer training; the existing Copy runs only show that repeating gold data is
  not enough.
- Vi-AbSQA is not included: the question comes from the English results.
