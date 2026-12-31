# Pre-registration: the released Paraphrase code on ACOS, with and without the augmented data (2026-12-31)

Status: written before any run that decodes the test set. The author approved the experiment on 2026-12-31. Only smoke tests (at most 6,400 training texts, one epoch, 32 dev reviews in place of the test set) came before.

## Question
Our unaugmented Paraphrase model scores below the published values on ACOS (58.17 against 59.87 to 61.16 on Restaurant, 41.91 against 43.00 to 43.51 on Laptop). Does the augmented data also help when the authors' own code trains the model?

## Known before this was written
All test scores of the main study. The published values above. The 20 epochs, the learning rate and the marked template of our code were not chosen on these runs.

## Setting
Code: github.com/IsakZhang/ABSA-QUAD at ce4d4a5, cloned at run time, not redistributed (no licence). Settings of its run.sh, unchanged: t5-base, 20 epochs, batch 16, learning rate 3e-4, weight decay 0, last state (no selection on dev), greedy decoding,
at most 128 tokens for input and target. Edits: the default of one argument (the code does not start without it), the seed option is applied, the predictions are saved. Versions: transformers 4.0.0, pytorch_lightning 0.8.1 as required by the authors; sentencepiece 0.1.96 instead of 0.1.91;
PyTorch 2.8.0 with TF32 matrix products as in the PyTorch of that time, because the older versions do not run on this GPU.
Data: the official ACOS splits. The texts are identical to those in the release of the MvP code; the labels differ in one empty opinion of a training review and in the spelling of one category.

| arm | training texts (Restaurant / Laptop) | steps |
|---|---|---|
| `none` | gold: 1,530 / 2,934 | 1,900 / 3,660 |
| `prop` | gold + `cv_<d>_vote.jsonl` + ADA joint: 15,155 / 30,085 | 18,940 / 37,600 |

The limit of 128 tokens cuts the target of 3 and 164 training texts of `prop` (0 and 1 of `none`); this is left as released.
Seeds 42 123 2024 7 99, NVIDIA RTX PRO 6000 on Modal, 20 runs, `outputs/op_<d>_<arm>/seed_<s>`.

## Tests, read once when all 20 runs are in and the audit is clean (`experiments/orig_analysis.py`)
- Primary: `prop` minus `none` per dataset, two-sided Welch test on per-seed test quad F1, Holm over 2, 95 % interval.
- F1: exact match of quads as sets, spaces removed on both sides (the decoder of transformers 4.0 joins punctuation).
- Descriptive, no test: the F1 of the released scorer, `none` against our unaugmented model and the published values. An interval over resampled test reviews.

## What will be written, fixed now
- Primary significant: the gain also appears with the released code on that dataset. Both arms run for 20 epochs, so `prop` takes ten times as many steps; this study has no Copy control and does not separate data from training length.
- Primary not significant: a gain with the released code was not shown on that dataset; the interval is given and the limitation is stated in the main text.
- Whether `none` reaches the published values is reported in either case.
No seed, dataset or setting is added after the scores are seen. A run that stops for technical reasons is repeated with the same seed.
