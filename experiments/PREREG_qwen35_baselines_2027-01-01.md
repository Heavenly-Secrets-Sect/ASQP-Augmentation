# Pre-registration: Qwen3.5-9B trained on the sets of EDA, GenDA and ADA (2027-01-01)

Status: written before any run of these arms.

## Question
The main table compares augmentation methods in three paradigms. For the instruction-tuned paradigm only gold, Copy and our method were run on Qwen3.5-9B. Is our method better than
augmentation methods from the literature with this model too?

## Known before this was written
The test scores of the arms `none`, `copy`, `prop` and `mvpt` of Qwen3.5-9B, and all results of these three methods with T5 / ViT5 and with Extract-Classify. The three sets are
fixed procedures made for those earlier studies; nothing is chosen for Qwen3.5-9B.

## Arms
| arm | training data |
|---|---|
| `eda` | gold + span-safe EDA |
| `genda` | gold + GenDA |
| `ada` | gold + ADA joint |

Files: `data/aug/{eda,genda,ada_joint}.jsonl` (Vi-AbSQA) and `data/aug/acos_{rest,laptop}_{eda,genda,ada_joint}.jsonl`, the same as in the other two paradigms.
Model, prompt, LoRA rank 32, alpha 16, learning rate, batch 16, text order of the quads, greedy decoding and the locked packages are those of the existing arms. RTX PRO 6000 on Modal.
Seeds 42 123 2024 7 99, fixed: no seed is added whatever the result. 45 runs, `outputs/llm35/<d>_<arm>/seed_<s>`. Dev is not used, the last checkpoint is decoded once on test.

Epochs: 5, as for gold, for all three arms. Our method keeps its 1 epoch over a set about ten times gold. Optimiser steps:

| | Vi-AbSQA | ACOS Restaurant | ACOS Laptop |
|---|---|---|---|
| gold | 670 | 480 | 920 |
| EDA, GenDA | 1335 | 960 | 1835 |
| ADA | 1805 | 1310 | 3795 |
| our method (`mvpt`) | 1343 | 948 | 1881 |

So EDA and GenDA get about the steps of our method and ADA gets more; an advantage of our method could not come from longer training.
Not run, for cost: Concat and Review Combination with Qwen3.5-9B, and all three methods with Gemma-7B. The table says so.

## Tests, read once when all 45 runs are in and the audit is clean
- Primary: `mvpt` minus each of `eda`, `genda`, `ada`, two-sided Welch test on per-seed test quad F1, Holm over the 3 methods within a dataset, 95 % interval.
- Without correction: each of the three minus gold (`none`), and minus `copy`.
- Reported: mean and sample standard deviation of precision, recall and F1.

## What will be written, fixed now
- Significant after Holm: our method is better (or worse) than that method on that dataset with this model.
- Not significant: a difference was not shown; the interval is given and it is not called equality.
Every result is reported, also where a baseline is better than our method.

## Order
One job first (`s35b_rest_42`, three runs that count) to measure the cost. The other 14 jobs start after the author has seen the cost. A budget that runs out delays the reading; it does not
reduce the seeds.
