<!-- Approved copy of notes/PREREG_llm_study_2026-12-20.md, committed 2026-12-21 so the commit date documents that the plan precedes the test results. -->
# Pre-registration (DRAFT, written before any run): LLM labellers and LLM students, 2026-12-20

Status: APPROVED 2026-12-21 by the author (user), with the decisions listed at the end under 'Decisions of 2026-12-21'. Labelling of the pools by g7 and l8 and the first Study 2 runs (none / copy, Rest, Vi, Laptop) have been run; no test score of Study 1 or Study 2 has been opened. See the section 'Changes since the draft' at the end. Rules that apply (CLAUDE.md, split-usage rule):
prompts and design choices use train and inner-dev only, never test and never the errors of the official dev; the test
set of each study is decoded once, after all its jobs are in; metrics are recomputed from predictions; compute only on
accounts 2152 (kit2003) and BI1 (hectors18), RTX PRO 6000, competition source `generalist-gaming-agent` attached.

## Why
Round ll found that a GPT-4.1-mini labelled pool lowers the student below the unaugmented model (-10.9 / -11.6 / -5.2 F1).
One LLM, one prompt and ten examples cannot support a general claim. Round ab found that no single pipeline component is
necessary. Two questions follow: (Q1) is the harm specific to that labeller, or does it hold for other LLMs, larger
LLMs, and an LLM that is given the same multi-view consensus? (Q2) does an LLM fine-tuned on the gold data make a
better teacher than the T5 teachers? Study 2 repeats the main comparison with the advisor's INLG recipe (Gemma-7B +
LoRA) as the student model, so the claim does not depend on the T5-family student.

## Study 1: other labellers, student unchanged (ViT5-base / T5-base, protocol of the main study)
Pool: the same filtered pool of rewritten reviews (data/aug/*_pool_train.jsonl), grounding filter as in the vote.
Student: gold + labelled pool + ADA joint, text order, batch 8 x 2, lr 1e-4, seeds 42 123 2024 7 99, three datasets.

Arms (labeller -> pool file `data/aug/ls_<d>_<labeller>.jsonl`, arm name `ls_<d>_<labeller>`):
| id | labeller | decoding | notes |
|---|---|---|---|
| q14 | Qwen2.5-14B-Instruct | greedy, one pass | same prompt as llm_asqp.py (10 shots, shot seed 42, category inventory) |
| q32 | Qwen2.5-32B-Instruct | greedy, one pass | size effect within one family (bf16, about 64 GB) |
| g7 | Gemma-7B instruct | greedy, one pass | second family |
| l8 | Llama-3.1-8B-Instruct | greedy, one pass | third family |
| q32v | the labeller of the best-performing single-pass arm on the INNER dev split, decided by the rule below | 25 views: 5 quad orders x 5 samples (T=0.7), keep a quad if >= 13 of 25 agree | LLM with the same consensus as the method |
| ft | Qwen2.5-7B + LoRA fine-tuned on the gold train set (INLG recipe), seeds 42 | 5 element orders x 5 views as MvP, vote >= 13 / 25 | fine-tuned LLM as teacher (Q2) |

Rule for q32v (fixed now): the single-pass LLM with the highest mean quad F1 when its labels are scored against the gold
labels of the INNER-dev reviews (reviews of inner_dev passed through the same prompt), never the official dev or test.
Prompts are frozen after a smoke test on 20 inner-train reviews; no prompt tuning on any split afterwards.

Tests (primary): each arm vs the proposed method (cv_<d>_v2), two-sided Welch on per-seed test quad F1, Holm over the
6 arms x 3 datasets = 18 comparisons. Secondary (descriptive, uncorrected): each arm vs the unaugmented model; F1 by
implicit type; precision / recall; pool statistics (quads per text, implicit share, neutral share).
Expected outcomes are NOT assumed: a result of "all LLM labellers below the method" is as reportable as the opposite.

## Study 2: INLG recipe (Gemma-7B + LoRA) as the student
Package: llm/ (inlg.py, pipeline.py), the recipe and arms of llm/README.md, run on one RTX PRO 6000 instead of an A100.
Arms: none, prop, copy (the main comparison and its control). The five literature methods (eda, concat, ada, genda, rc)
are run after these three if the quota allows, in the order of llm/README.md. Seeds: 42, 123, 2024, 7, 99 (as in every
other study; decided by the authors on 2026-12-20). Primary test per dataset: prop vs none, two-sided Welch, Holm over
the 3 datasets; secondary: prop vs copy, and each literature arm vs none (Holm over the arms run).
Study 2 is reported next to Table main.

## Scoping down after the runs (decided now, to avoid a garden of forking paths)
The authors will run the full family above and decide afterwards which results enter the paper. The family is fixed
here: the Holm correction of each primary test counts ALL arms and datasets listed, whether or not an arm is later
dropped from the text. An arm that is dropped is mentioned in one sentence with its result, and nothing is added to the
family after results are seen. Any extra arm proposed later is labelled exploratory.

## Compute budget (estimates; a pilot replaces them)
| item | jobs | estimated RTX-hours |
|---|---|---|
| labelling, Study 1 single pass (4 LLMs x 3 datasets) | 12 | about 6 |
| labelling, consensus arm q32v | 3 | about 6 to 10 |
| fine-tune ft teacher (LoRA, one per dataset) + labelling | 3 + 3 | about 10 |
| student jobs, Study 1 (6 arms x 3 datasets x 5 seeds) | 90 | about 25 (3 to 4 jobs share a GPU) |
| Study 2 (none, prop, copy x 3 datasets x 5 seeds) | 45 | about 105 (A100 figures of the README: none 0.4, prop and copy 3.3 h per run; a pilot replaces this) |
Total about 150 RTX-hours against 2 accounts x 30 h = 60 h per week: about three weeks if an RTX job is as slow as an A100 job (the pilot decides; HOANHHNE rejoining would cut it to two). Order: Study 1 labelling and
students first (cheap, most informative), then the fine-tuned teacher, then Study 2.

## Pilots before the real runs (no test decoding)
1. One INLG job (vi_none, one seed) and one prop job on the RTX PRO 6000: measures hours per job and memory.
2. One labelling pass of Qwen2.5-14B on 300 inner-train pool texts: measures texts per second, checks the output format.

## Open decisions for the authors
- Model weights: Gemma, Llama and Qwen2.5 as official Kaggle Models (no upload, Internet off) if the needed sizes exist;
  otherwise upload the missing sizes as private Kaggle Models from the local Hugging Face cache.
- Whether HOANHHNE rejoins (now excluded) to halve the wall time.

## Changes since the draft (2026-12-21), each decided before any test of Study 1 / Study 2 was opened
1. Study 2 backend: Gemma-7B + LoRA is trained with the Unsloth backend for all arms (user decision); peft 0.21.2 / accelerate 1.15.0 of the Kaggle image, transformers 4.57.6 (notes/DEVIATIONS.md 2026-12-20). No arm mixes backends.
2. Study 2 seeds: 42 and 123 first (user decision, one run's cost was unknown); the other three seeds (2024, 7, 99) follow. The family (3 arms x 3 datasets x 5 seeds) and the Holm correction are unchanged; with 2 seeds the tests have almost no power, so only effect sizes are read until all five seeds are in. experiments/li_analysis.py enforces "test read once, when every planned run is in".
3. Measured cost (Unsloth, RTX Pro 6000, one job at a time): Rest copy 71 min, Laptop copy 130-133 min, Rest none 12-13 min, Vi none 22 min per run. Study 2 with five seeds is therefore about 45 runs ~ 50-55 GPU-hours, not the 105 hours of the draft (A100 figures).
4. Labelling cost: Gemma-7B-it 109 min and Llama-3.1-8B-Instruct 178 min for the whole pool (48,513 texts), run next to another job; Qwen-14B about 4.5 texts/s alone. The labelling budget of the draft (6 to 10 h) is about right.
5. Pool statistics (experiments/pool_stats.py, train-side, descriptive): Gemma-7B-it keeps few texts and few quads (Vi 4,984 of 15,907 texts, 1.22 quads/text; Rest 3,119; Laptop 10,923); Llama-3.1-8B is close to GPT-4.1-mini in size (Rest 10,728 texts, 19,138 quads) with more implicit opinions on ACOS. These differences are reported, not used to change the family.
6. Student rounds: lss (30 jobs: g7 and l8, 3 datasets, 5 seeds). q14 and q32 follow when lsq finishes; q32v and ft need the steps below. ls_analysis.py computes the primary test only when all 18 comparisons of the family have their runs.

## Still to design (not built)
- q32v: rule fixed in the draft (the single-pass LLM with the highest mean quad F1 of its labels against the gold labels of the INNER-dev reviews). Needs one more labelling job per LLM on the inner-dev reviews (prompt and shots unchanged, shot reviews taken from inner-train only), scored with src/asqp_common.score; then the 25-view run (5 quad orders x 5 samples at T=0.7, keep a quad if >= 13 of 25 agree) of the winner on the three pools.
- ft: Qwen2.5-7B + LoRA (INLG recipe, Unsloth) trained on the gold train set of each dataset (seed 42), then labelling the pool with 5 element orders x 5 views and the same vote as the method; the label subcommand of llm/inlg.py exists but is unused and untested for this purpose. Uses the same Gemma/Qwen public Kaggle Model copies; Qwen2.5-7B is an official Kaggle Model.

## Decisions of 2026-12-21 (author), recorded before any test of Study 1, 2 or 3 was opened
1. This document is approved as written above (families, tests, Holm counts, q32v and ft rules, Unsloth backend, test read once per study).
2. Follow-up rounds inside the approved families (lss for Qwen-14B and Qwen-32B pools, the remaining Study 2 seeds) may be released without asking each time; each release is announced afterwards.
3. Study 2 seeds 2024, 7 and 99 are run after the 12 jobs of lt.2 have finished and their audit is clean.
4. Study 2 does not include the five published augmentation arms (eda, concat, ada, genda, rc) for now; they stay "if quota allows" and would be labelled as an extension decided before their runs.
5. Paradigms of the paper: two, classification-based (Extract-Classify) and generation-based; the instruction-tuned LLM (Study 2) is a robustness check inside generation, and Study 3 below separates the instruction format from the backbone.
6. q32v and ft are built after lsq has finished (q32v needs to know which LLM labels best on the inner-dev reviews); nothing about them is run before their jobs are planned and added to this document.
7. HOANHHNE stays excluded; no further account probes (the author keeps the status of the accounts).
8. Open: target journal level (Q1 or Q2); it decides whether a human check of label quality and a low-resource regime are added.

## Study 3 (added 2026-12-21, before any run): does the instruction format matter for the seq2seq student?
Question: is the gain of the augmented data the same when the seq2seq student (ViT5-base on Vi, T5-base on ACOS) is trained with a natural-language instruction in front of the review, as in the INLG prompt, instead of the bare review of the Paraphrase template?
Implementation: src/train_paraphrase.py --instruction nl (default none leaves every run unchanged). Fixed prompt, no tuning: "Extract all aspect sentiment quadruples (category, aspect, opinion, sentiment) from the {restaurant|laptop} review. Review: " + review; target format, tuple order, batch 8 x 2 and lr 1e-4 as in the main study.
Arms per dataset (seeds 42 123 2024 7 99): inst_none (gold only) and inst_prop (gold + vote + ADA joint, text order). References that already exist: cf_none / ac_<d>_none and cv_<d>_v2 with the bare review.
PRIMARY: inst_prop vs inst_none, two-sided Welch on per-seed test quad F1, Holm over the 3 datasets (does the gain survive the instruction format). SECONDARY (descriptive): inst_none vs bare none (format effect on the unaugmented model), inst_prop vs bare prop, F1 by implicit type.
Test read once, after all 30 runs are in. A null or negative result is reportable.
