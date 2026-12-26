"""q32v selection (pre-registered 2026-12-21, experiments/PREREG_llm_study_2026-12-21_approved.md): which single-pass LLM labeller labels best?
Reads outputs/ls_select/<d>_<llm>/test_predictions.jsonl (round lsi: the LLM's quads for the INNER-DEV reviews, prompt shots from inner_train),
applies the same grounding filter as the pool (explicit spans must occur in the text as whole words), scores against the gold inner-dev quads (src/asqp_common.score)
and prints quad F1 per dataset and the MEAN over the three datasets. The winner = highest mean. No official dev or test is read.
    python3 experiments/q32v_select.py  -> outputs/q32v_select.json
    python3 experiments/q32v_select.py q32 q4  -> only these LLMs, outputs/q32v_select_q32_q4.json (gate of PREREG_study1_amendment_2026-12-26.md)
"""
import json
import os
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from aug.st_scorer import found  # noqa: E402

LLMS = sys.argv[1:] or ["q14", "q32", "g7", "l8"]
INNER = {"vi": "data/restaurant_v1/inner_dev.jsonl", "rest": "data/acos/rest/inner_dev.jsonl", "laptop": "data/acos/laptop/inner_dev.jsonl"}
res, missing = {}, []
for llm in LLMS:
    for d, path in INNER.items():
        f = f"outputs/ls_select/{d}_{llm}/test_predictions.jsonl"
        if not os.path.exists(f):
            missing.append(f)
            continue
        gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(path)}
        rows = load_jsonl(f)
        assert {r["id"] for r in rows} == set(gold), f"{f}: ids differ from {path}"
        kept = [{"gold": [tuple(q) for q in r["gold"]], "pred": [tuple(q) for q in r["pred"] if found(q[1], r["text"]) and found(q[2], r["text"])], "n_invalid": 0} for r in rows]
        assert all(set(k["gold"]) == gold[r["id"]] for k, r in zip(kept, rows)), f"{f}: gold differs from inner_dev"
        m = score(kept)["quad"]
        res[(llm, d)] = {"f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "n": len(rows)}
print("missing:", missing or "none")
if missing:
    sys.exit(2)
print("quad F1 on inner_dev (grounded labels):")
print(f"{'LLM':5s} " + " ".join(f"{d:>7s}" for d in INNER) + "   mean")
means = {}
for llm in LLMS:
    v = [res[(llm, d)]["f1"] for d in INNER]
    means[llm] = S.mean(v)
    print(f"{llm:5s} " + " ".join(f"{x:7.2f}" for x in v) + f"  {means[llm]:6.2f}")
win = max(means, key=means.get)
print("WINNER (highest mean):", win)
json.dump({"per": {f"{l}:{d}": r for (l, d), r in res.items()}, "mean": means, "winner": win}, open("outputs/q32v_select" + "".join(f"_{x}" for x in sys.argv[1:]) + ".json", "w"), indent=1)
