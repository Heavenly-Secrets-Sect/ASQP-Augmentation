# Study 1, amendment of 2026-12-26: another LLM for the voting arm

Written before the new LLM has labelled any inner-dev or pool review and before any test score of Study 1 has been read.
It changes one arm of `PREREG_llm_study_2026-12-21_approved.md`; everything not named here stays as registered.

## Why
The voting arm (`q32v`, Qwen2.5-32B-Instruct, 25 views) cannot be finished at present: no GPU that holds the model is available, and the model
is not offered by the inference services that were checked. The Vi shards that exist were cut at 700 tokens and were already discarded
(`notes/DEVIATIONS.md`, 2026-12-24). The reason is compute, not a result: no student was trained on 25-view labels.

## Rule, fixed now
1. Candidate: Qwen4-35B-A3B (open weights, Apache 2.0; mixture of experts, 35B parameters, 3B active), served by the FPT AI Marketplace in
   NVFP4 (4-bit) according to the provider's model page. Thinking is switched off. It is tried first because it is free of charge there.
2. Gate: single-pass labels of the inner-dev reviews, with the prompt, the 10 shots (drawn from inner_train, seed 42), 10 reviews per call,
   temperature 0, cap 1024 tokens, grounding filter and scorer of the first selection (`experiments/q32v_select.py`). The candidate replaces
   Qwen2.5-32B if its mean quad F1 over the three datasets is at least that of Qwen2.5-32B on the same reviews (28.137). It is run once;
   neither the prompt nor the settings are changed after the score is seen.
3. If the gate is passed: arm `q4v` takes the place of `q32v` (25 views: 5 element orders x 5 samples, T 0.7, top_p 1, a quad is kept with at
   least 13 of 25 votes and spans that occur in the review). The primary family stays at 6 arms x 3 datasets = 18 comparisons with Holm.
4. If it is not passed: the same measure is taken for a fixed list, Qwen4-35B-A3B, Gemma-4-31B, DeepSeek-V4.1-Flash-1214 and
   Mistral-Small-3.2-24B, and the highest mean labels the pools, whether or not it reaches 28.137. This score of Qwen4-35B-A3B is reused.
5. The single-pass labels of the model that is used (`q4`) are also trained on, to separate the effect of the vote from that of the model.
   This arm was not registered, so it is exploratory: reported without a place in the Holm family.
6. The test is read once, after all arms are in, as registered.

## Known differences from the other arms, to be stated in the paper
- 4-bit weights behind an API instead of bf16 weights run by us. The served version can change; the model name returned with each call is stored.
- The server ignores `seed` and `top_k` (tested on 2026-12-26: `top_k` 1 gave different answers), so calls cannot be repeated exactly. All raw
  answers are kept, and the labels can be voted again from them.
- The model is newer than the public ACOS and Vi-AbSQA data and may have seen them in training. The same holds for the other LLM labellers.
- Its students run on a T4, like the proposed method they are compared with; the students of q14, q32, g7 and l8 ran on an RTX PRO 6000.

## Checks made before this text
Four prompts with inner-train reviews (format, thinking off, five answers per call). No score was computed.

## Result of the gate and change of the answer cap (2026-12-26, before any pool review was labelled)
Mean inner-dev quad F1 of Qwen4-35B-A3B 28.340 (Vi 30.17, Rest 40.40, Laptop 14.45) against 28.137: passed. The two models are level: the 95 %
bootstrap interval of the difference over reviews is -1.7 to +2.0.
Change, approved by the authors: the cap of one answer is 2048 tokens for the pool labels of `q4` and `q4v`, not 1024. At 1024, 5 of the 43 Vi
answers (0 of 90 on ACOS) were cut, because the model often writes an analysis before the JSON object, and a cut answer loses labels of its 10
reviews. This departs from point 2 above (settings unchanged after the score). It was not needed to pass the gate and it can only help the LLM
labeller, i.e. it works against the proposed method. Nothing else is changed.
Execution: `scripts/fpt_label.py` in `.github/workflows/fpt-label.yml` (GitHub-hosted runner, no GPU).
