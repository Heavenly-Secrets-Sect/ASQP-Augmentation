# Pre-registration: code form versus plain text for the Gemma-7B student (2026-12-25)

Status: written before any run of the text arm. Preparation approved by the author on 2026-12-25; the runs wait for a separate go. Nothing below may be changed after the first text run starts; a change
before that is logged in notes/DEVIATIONS.md.

## Question
The Gemma-7B student receives the task as a Python function and answers with one `quadruplet_list.append({...})` line per quadruple. Does this code form give a better test quad F1 than the same content
in plain text? Until this study is in, the paper makes no claim about the benefit of the code form.

## Arms (gold training data only, no augmentation)
| arm | runs | prompt and target |
|---|---|---|
| code | `outputs/llm/<d>_none/seed_<s>`, the 15 runs of Study 2, not repeated | profile `gemma` |
| text | `outputs/llm/<d>_none_text/seed_<s>`, 15 new runs | profile `gemma_text` |

Datasets: Vi-AbSQA, ACOS Restaurant, ACOS Laptop. Seeds: 42, 123, 2024, 7, 99.

What differs: the prompt and the target, nothing else. The text prompt gives the same information in the same order: the domain, the review twice, the four steps, the implicit elements, the three sentiment
labels, the form of an output line. The text target has the same fields in the same order with the same category words, sentiment labels and `NULL`:

    code   quadruplet_list.append({"category": "food quality", "aspect": "food", "sentiment": "negative", "opinion": "lousy"})
    text   category: food quality | aspect: food | sentiment: negative | opinion: lousy

What stays: google/gemma-7b, LoRA and optimiser settings, 5 epochs, batch 16, loss over prompt and target, quad order of the data, Unsloth backend, beam 5, the rule for the answer limit (longest training
target + 32 tokens), RTX PRO 6000, versions of torch, transformers, tokenizers, peft and unsloth. Both parsers drop a line without all four fields, a known category and a valid sentiment.
The prompt was written once and is not tuned on any split.

## Test
Primary: code minus text per dataset, two-sided Welch test on the five test quad F1 scores, Holm over the 3 datasets, with the 95 % interval. Descriptive only: precision, recall, reviews with an invalid
line, training and decoding time. Script: `experiments/ct_analysis.py`; it scores nothing until all 15 text runs are in and the audit is clean. The test scores of the text arm are read once.

## What will be written, fixed now
- Code better after Holm on a dataset: the code form helps there, with the difference and the interval.
- Text better after Holm on a dataset: said in the paper with the same prominence. The recipe of Study 2 stays as it was run, and no benefit of the code form is claimed.
- Neither: no difference was detected; the interval is given. This is not evidence that the two forms are equal.
The result is reported in every case, and no arm, seed or dataset is added after it is seen.

## Known limits, stated now
- The test scores of the code arm were read before this plan was written (Study 2). The text arm has not been run.
- Power is low. With the standard deviations of the code arm (0.47 / 0.96 / 2.52 F1 on Vi / Rest / Laptop) in both arms, 80 % power needs a difference of 1.0 / 2.0 / 5.1 F1 without correction and
  1.2 / 2.4 / 6.3 F1 at the first Holm step.
- The form changes the sequence length: the text sequences have 0.65 of the tokens of the code sequences and the text targets 0.52 to 0.54. As the loss covers the whole sequence, the share of prompt and
  target tokens in the loss changes too. The study compares the two forms as a whole, not the syntax alone.
- The code arm ran on Kaggle and the text arm would run on Modal: same GPU type and library versions as above, but accelerate 1.15.0 / 1.16.0 and Python 3.13 / 3.12.
- One text prompt and one text target are tested. The result does not speak for every possible plain-text form, nor for training with augmented data.

## Cost
15 runs. The code runs took 22 / 12 / 20 min each, 4.5 GPU-hours or about 18 USD in all; the shorter text sequences should need less. Limit for the launch: 24 USD (8 USD per dataset).

    python3 -m modal run --detach scripts/modal_llm.py::launch --tag ct --jobs ct_vi,ct_rest,ct_laptop --max-usd 24
    python3 experiments/ct_analysis.py --allow-partial      # audit only, while runs are missing
    python3 experiments/ct_analysis.py                      # once
