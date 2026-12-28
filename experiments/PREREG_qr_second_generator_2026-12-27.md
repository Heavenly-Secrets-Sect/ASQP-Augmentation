# Pre-registration: the proposed method with another generator (round qr, 2026-12-27)

Status: written before the pool is generated and before any teacher or student of this study is trained. Approved by the author on 2026-12-27: the
generation of the pool. The training runs on Kaggle T4 wait for a separate go. A change before the first student run is logged in
`notes/DEVIATIONS.md`; nothing is changed after it.

## Question
All augmented data of the paper starts from one pool written by one LLM, GPT-4.1-mini (April 2025). Does the method still help the compact student when
a newer, open LLM rewrites the reviews?

## The new pool
- Generator: Qwen4-35B-A3B (released December 2026, Apache 2.0), served by FPT in NVFP4, thinking off, temperature 1.0 as before, top_p 1.
- Same script (`src/aug/synth_reviews.py --mode infill`), prompts, random seed, hidden passages, filters and stopping rule as the GPT pool: call number i
  sends the same prompt to both LLMs until the new pool has 20,000 / 14,300 / 27,500 reviews (Vi-AbSQA / ACOS Restaurant / ACOS Laptop).
- Then the same pool filter (`src/aug/st_scorer.py pool`), which removes texts close to a review outside the training set.
- Two additions, decided on calls with training reviews only: an answer is cut at 2,048 tokens and then dropped as a whole (the model sometimes thinks aloud;
  the longest answer of the GPT pools has 1,393 tokens), and a line with a letter of a non-Latin script is dropped (the model sometimes mixes in Chinese;
  no training review and 1 of the 61,800 GPT texts has such a letter). The numbers dropped are reported.
- The prompt is not tuned for the new LLM. No score of any kind decides whether the pool is used: it is generated once and used as it is.

## Teachers, vote, student: unchanged
Five MvP teachers per dataset (seeds 42 123 2024 7 99, gold training data, settings of round cv), 25 views, a quad is kept with at least 13 votes and spans
that occur in the text. The teachers are trained again, because the checkpoints of round cv were deleted after labelling. Student: gold + voted pool + the
same ADA joint file, quads in text order, batch 8 x 2, learning rate 1e-4, seeds 42 123 2024 7 99, Tesla T4.

| arm | runs |
|---|---|
| new: Qwen4 pool | `outputs/qr_<d>/seed_<s>`, 5 per dataset |
| unaugmented model | `cf_none`, `ac_rest_none`, `ac_laptop_none`, the 10 seeds of the main study, exist |
| proposed, GPT pool | `cv_<d>_v2`, seeds 42 123 2024 7 99, exist |

## Test
Primary: Qwen4 pool minus the unaugmented model per dataset, two-sided Welch test on per-seed test quad F1, Holm over the 3 datasets, 95 % interval.
Secondary, without correction: Qwen4 pool minus GPT pool with the 95 % interval; on ACOS, Qwen4 pool minus the tuned unaugmented model of study E1.
Descriptive: precision and recall; size of the pools, share of texts dropped by each filter, quads per text, implicit share, share of quads kept by the vote.
The test scores of the new arm are read once, when its 15 runs are in and the audit is clean.

## What will be written, fixed now
- Better than the unaugmented model after Holm on a dataset: the gain does not depend on GPT-4.1-mini there.
- Not significant on a dataset: the gain was not shown with the second generator there; the interval is given, and the paper does not say that the method is
  independent of the generator.
- Significantly worse: said with the same prominence.
- The interval of Qwen4 pool minus GPT pool is reported in every case. An interval that includes zero is not called equality.
The result is reported in every case. No generator, dataset or seed is added after it is seen, and the main table keeps the GPT pool.

## Known limits, stated now
- The scores of the two existing arms were read long before this plan.
- Two things change against `cv_<d>_v2`: the pool and the new training of the teachers. A difference between the two pools can come from either.
- One pool per generator. The served model can change, and the server ignores `seed`, so the pool cannot be generated again exactly; all raw answers are kept.
- The generator is newer than the public test sets and may have seen them. The two filters against dev and test overlap are the same as for the GPT pool.
- Qwen4-35B-A3B is also the labeller of the arms q4 and q4v of Study 1, which label the GPT pool. No arm combines both uses.
- Five seeds against ten detect a difference of about 1.0 / 1.7 / 1.2 F1 (Vi / Restaurant / Laptop) with 80 % power before correction; the gains of
  the GPT pool were 2.8 / 2.7 / 2.6.

## Commands
    python3 scripts/fpt_label.py full --task rewrite --out outputs/qr_fpt --minutes 165        # .github/workflows/fpt-rewrite.yml, no GPU

## Amendment of 2026-12-27: a third generator, GPT-6 Luna
Written before the pool of either new generator exists and before any teacher or student is trained. Approved by the author on 2026-12-27. What is not named here stays as above.

- Why: OpenAI switches GPT-4.1-mini off on 2027-01-14 and names GPT-6 Luna as its replacement (its deprecation page, read on 2026-12-27). After that day the generator of
  the main study cannot be called any more, so the method should be shown with the model that takes its place.
- Generator: `gpt-6-luna` through the OpenAI API, `reasoning_effort` none, temperature 1.0, answers up to 2,048 tokens. OpenAI offers no dated snapshot, so the model can change;
  the days of the calls are reported. Script `scripts/luna_rewrite.sh`: the same prompts, seed, filters and stopping rule, with the two additions named above.
- Checked before this text: ten calls per dataset with training reviews (format, no reasoning tokens). No score was computed.
- Arm: `outputs/gr_<d>/seed_<s>`, 5 seeds per dataset. The new teachers are trained once and label the pools of both generators, so a difference between the two new pools does not
  come from the teachers.
- Primary family, replacing the one above: each new pool minus the unaugmented model, 2 generators x 3 datasets = 6 comparisons with Holm.
- Secondary, without correction: each new pool minus the GPT-4.1-mini pool, and on ACOS minus the tuned unaugmented model of study E1.
- The test scores of both new arms are read together, once, when all 30 runs are in and the audit is clean. If one pool cannot be finished, this is reported and the family stays at 6.
- The wording rules above hold for each generator on its own.

Amendment 2026-12-28 (before any student finished, no score read): the 30 students run on an RTX PRO 6000 (Modal) instead of a Tesla T4; everything else is unchanged.
