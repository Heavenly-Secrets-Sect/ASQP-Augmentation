# Pre-registration: Copy control for the released Paraphrase code on ACOS (2027-01-01)

Status: written before any Copy run with the released code. The 20 runs of `experiments/PREREG_orig_paraphrase_2026-12-31.md` had been read (prop minus none: +1.69 on Restaurant, Holm 0.005; +0.67 on Laptop, Holm 0.20), so this control is post hoc with respect to them. The author approved it on 2027-01-01.

## Question
The proposed set takes about ten times as many steps as the gold set. Does it do better than the same number of steps on copies of the gold reviews when the authors' code trains the model?

## Setting
As in the earlier registration: same code, commit, edits, versions, GPU type, seeds 42 123 2024 7 99. New arm `copy`: gold + `data/aug/cp_<d>_copy.jsonl`, the Copy control of the main study, 15,155 / 30,085 training texts, as many as `prop`. 10 runs, `outputs/op_<d>_copy/seed_<s>`.

## Known weakness, found before these runs
The runs of `prop` read the quads in the order in which the files store them; the vote stores them sorted by category. In the voted texts with several quads, this is the order of the text in 42 % (Restaurant) and 46 % (Laptop) of the cases, in the gold reviews and their copies in 89 % and 83 %. The proposed method sorts the quads by their position in the text, and this step was not carried over to the released code. `prop` is thus not exactly the proposed method, and the difference to `copy` includes this difference in order. In the main study, the stored order lowered the mean of the proposed student by about 0.9 F1 on Restaurant and 0.3 on Laptop (five seeds), so `prop` may be at a disadvantage here.

## Tests, read once when all 10 runs are in and the audit is clean (`experiments/orig_copy_analysis.py`)
- Primary: `prop` minus `copy` per dataset, two-sided Welch test on per-seed test quad F1 (spaces removed), Holm over 2, 95 % interval.
- Secondary, uncorrected: `copy` minus `none`. Descriptive: intervals over resampled test reviews.

## What will be written, fixed now
- Significant and positive: with the released code, the gain on that dataset is not explained by longer training on the gold reviews alone.
- Not significant: an advantage over copies was not shown with the released code on that dataset; for Restaurant, this is stated next to the gain over the gold data and wherever that gain is claimed.
- Significant and negative: reported in the same places.
- The weakness above is stated in each case. No seed, dataset or setting is added after the scores are seen, except that `prop` in text order may be run as a separate, separately registered study. A run that stops for technical reasons is repeated with the same seed.

## Correction (2027-01-01, before any Copy run was scored)
The shares of multi-quad texts in text order given above were computed with another rule (the aspect first) than the one of the method (`text_order` in `src/asqp_common.py`, the first character of the aspect or the opinion). With the rule of the method, they are 58 % of the voted and 74 % of the joined texts on Restaurant, and 58 % and 86 % on Laptop. The tests and the wording are unchanged.
