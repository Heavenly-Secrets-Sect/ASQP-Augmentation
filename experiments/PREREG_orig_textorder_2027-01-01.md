# Pre-registration: the complete method with the released Paraphrase code, quads in text order (2027-01-01)

Status: written before any run of this arm. The 30 runs of `PREREG_orig_paraphrase_2026-12-31.md` and `PREREG_orig_copy_2027-01-01.md` had been read (prop minus none +1.69 on Restaurant, Holm 0.005, and +0.67 on Laptop, Holm 0.20; prop minus copy +3.45 and +1.84, both significant), so this study is post hoc. The author approved it on 2027-01-01.

## Reason
The proposed method lists the quads of every training target in text order. This step was left out of the earlier runs by oversight (arm `prop`, stored order). The new arm `propt` adds it and changes nothing else: same texts and quads, order changed in 3,382 of 15,155 targets on Restaurant (22.3 %) and 3,761 of 30,085 on Laptop (12.5 %), the same shares as in the main study.

## Setting
As before: same code, commit, edits, versions, GPU type, seeds 42 123 2024 7 99; 10 runs, `outputs/op_<d>_propt/seed_<s>`. As in the main study, the gold-only arm keeps the order of the annotators. The Copy control of the earlier runs keeps it too; text order would change 5 % and 3 % of the gold targets.

## Tests, read once when all 10 runs are in and the audit is clean (`experiments/orig_textorder_analysis.py`)
- Primary: `propt` minus `none` per dataset, two-sided Welch test on per-seed test quad F1 (spaces removed), Holm over 2, 95 % interval.
- Secondary, uncorrected: `propt` minus `copy`, `propt` minus `prop`. Descriptive: bootstrap intervals over test reviews and over reviews and seeds ("robust over test reviews" if the latter excludes zero).

## What will be written, fixed now
- Both versions are reported in the same table, with the order in which they were run and the reason. The version in text order is called the complete method.
- Abstract, contributions and conclusion use the result of the complete method, whatever it is, and say so if the two versions differ in significance on a dataset.
- Primary not significant on a dataset: a gain of the complete method over the gold data with the released code was not shown there.
- No further variant with the released code is run to change this result. A run that stops for technical reasons is repeated with the same seed.
