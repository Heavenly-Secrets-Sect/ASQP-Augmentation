# Pre-registration: Qwen3.5-9B trained on the labels of the MvP teachers (2026-12-28)

Status: written before any run of this arm. It adds the arm that experiments/PREREG_qwen35_2026-12-27.md left out for cost ("No arm with the MvP votes is run on Qwen3.5-9B").

## Question
In the paper, Qwen3.5-9B gains from texts labelled by its own fine-tuned copy, and Gemma-7B does not gain from texts labelled by the MvP teachers. Labels, model, epochs, LoRA rank,
quad order of the gold arm and decoding all differ. Does the labeller make the difference when the model and everything else stay the same?

## Known before this was written
The test scores of all existing arms were read on 2026-12-28 (own labels minus gold: +2.43 / +0.53 / +1.15 on Vi-AbSQA / ACOS Restaurant / ACOS Laptop). An internal review of the draft asked for this arm.
For the compact student, the two label sources did not differ significantly.

## New arm `mvpt`
Gold + `data/aug/cv_<d>_vote.jsonl` (the voted pool of the main study) + the same ADA joint file. Everything else as arm `prop`: 1 epoch, text order, rank 32, alpha 16, greedy decoding,
seeds 42 123 2024 7 99, RTX PRO 6000. 15 runs, `outputs/llm35/<d>_mvpt/seed_<s>`. The number of steps follows the number of texts of the pool and can differ a little from `prop`.
It runs on Modal; `none`, `prop` and `copy` ran on a rented machine with the same type of GPU and the same locked packages.

## Tests, read once when all 15 runs are in and the audit is clean
- Primary: `prop` minus `mvpt` (own labels minus MvP labels) per dataset, two-sided Welch test on per-seed test quad F1, Holm over 3, 95 % interval.
- Key secondary: `mvpt` minus `none` (gold), Holm over 3.
- Without correction: `mvpt` minus `copy`.

## What will be written, fixed now
- Primary not significant: a difference between the two labellers was not shown for this LLM; the interval is given and it is not called equality.
- Primary significant: the labeller matters for this LLM on that dataset, in the direction found.
- `mvpt` significantly better than gold: the benefit for Qwen3.5-9B does not need its own labels, so the result of Gemma-7B is not explained by the MvP labels alone.
- `mvpt` not significantly better than gold: no gain was shown with the MvP labels. This does not prove that the labels explain Gemma-7B, whose training differs in other ways too.
Reported in every case. No seed, dataset or setting is added after the scores are seen.
