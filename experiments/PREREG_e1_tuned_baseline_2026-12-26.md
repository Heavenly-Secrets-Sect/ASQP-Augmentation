# Pre-registration: is the gain on ACOS only due to an untuned baseline? (E1, 2026-12-26)

Status: written before any new run. Preparation approved by the author on 2026-12-26; the runs wait for a separate go. Nothing below may be
changed after the first new run starts; a change before that is logged in notes/DEVIATIONS.md.

## Question
The unaugmented Paraphrase model on ACOS uses the settings chosen on Vi-AbSQA: learning rate 1e-4, the lowest of the three values tried there,
and at most 20 epochs. Nothing was tuned on ACOS. Does the proposed method still have a higher test quad F1 when the unaugmented model is tuned
on ACOS?

## Step 1: tuning on the inner split, no official test
Train on `inner_train`, checkpoint chosen on the official dev set (as in every run), score on `inner_dev`. ACOS Restaurant and Laptop, seeds
42 123 2024 7 99, Tesla T4.

| setting | learning rates | runs |
|---|---|---|
| short: at most 20 epochs, patience 5 | 3e-5, 5e-5, 1e-4, 2e-4, 3e-4 | `outputs/e1_<d>_lr<lr>_ep20`; 1e-4 exists as `outputs/pa_<d>_none` and is not repeated |
| long: at most 40 epochs, patience 10 | 5e-5, 1e-4 | `outputs/e1_<d>_lr<lr>_ep40` |

7 settings per dataset, 60 new runs. The linear decay runs over the maximum number of epochs, so "long" also means a slower decay.
Choice per dataset: the highest mean inner_dev quad F1 over the five seeds, without a margin in favour of the current setting. If the lowest or
the highest learning rate is chosen, the next value outward (2e-5 or 5e-4, same number of epochs) is run once with the same seeds and joins the
choice. Script: `experiments/e1_analysis.py select`; it prints nothing before all runs are in.

## Step 2: test
If the choice differs from the current setting, the unaugmented model is trained with it on the full training set with the 18 seeds of the
existing arms (`outputs/e1_<d>_tuned`). If it does not differ, the existing 18 runs (`ac_<d>_none`) are the tuned baseline.
Primary: proposed (`cv_<d>_v2`, 18 seeds, exist) minus tuned baseline per dataset, two-sided Welch test on test quad F1, Holm over the 2 datasets,
95 % interval. Descriptive: tuned minus current baseline; Copy minus tuned baseline; precision and recall.
Script: `experiments/e1_analysis.py test`; the new test scores are read once, after every run is in and the audit is clean.

## What will be written, fixed now
- Proposed better after Holm: the gain on that dataset is not explained by the settings of the baseline, within this grid.
- No difference detected, or the tuned baseline better: the paper says that the gain on that dataset depends on the baseline settings, and the
  abstract, the main results and the conclusion are changed accordingly.
In every case the tuned baseline is reported next to the main table, with the grid and the inner scores.

## Known limits, stated now
- The proposed method is not tuned: it keeps 1e-4 and 20 epochs. This favours the baseline. If the gain is lost, the study does not show whether
  a tuned version of the proposed method would keep it; that would be a new study.
- The test scores of the proposed method, of the current baseline and of Copy were read before this plan, and so were the inner scores of the
  current setting. No other value has been run on ACOS.
- The inner split was already used to design the method. Five seeds leave noise in the choice of the setting.
- Power of step 2: with the standard deviations of the existing arms, 80 % power needs a difference of 0.96 / 1.22 F1 (Restaurant / Laptop)
  without correction and 1.06 / 1.36 at the first Holm step.
- Copy is not tuned here. It has the size and the settings of the proposed set, so that comparison is already made at equal settings. A tuning
  of Copy (three learning rates, three seeds, about 32 GPU hours, and up to 75 more for the test) can be registered as its own study.
