# Extract-Classify with Copy (round `ecp`), written 2027-01-01 before any run

**Question.** The main table of the paper compares augmentation methods in three paradigms. Extract-Classify
(classification-based) lacks the Copy control that the other models have. Is the proposed data better than repeated
gold reviews for this model?

**Arms.** New: `ecp_<d>` = gold + `data/aug/cp_<d>_copy.jsonl` (the Copy sets of round `cp`, unchanged), for Vi-AbSQA,
ACOS Restaurant and ACOS Laptop. Existing: `ecm_<d>_v2` (proposed data), `ecm_<d>_none` (gold only).
Configuration of round `ecm`, nothing tuned. Extract-Classify does not use an order of the quads.

**Seeds.** 42, 123, 2024, 7, 99 on both sides. The number is fixed and will not be extended, whatever the result.

**Primary test.** Proposed minus Copy per dataset, test quad F1, two-sided Welch test, Holm correction over the 3 datasets.
Descriptive: Copy minus gold only (five seeds), precision and recall.

**Known before this plan.** All scores of round `ecm` (proposed minus gold only: Vi -4.28, Restaurant +3.21, Laptop +1.51
with five seeds) and of Copy with the other models.

**Reading.** The test scores are read once, when all 15 runs are in and the audit is clean. All results are reported.
**Hardware.** Tesla T4, like round `ecm`.
