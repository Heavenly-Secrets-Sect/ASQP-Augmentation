"""Train-side statistics of the labelled pools (descriptive, no test data, no model run). Study 1 of notes/PREREG_llm_study_2026-12-20.md.
Per dataset and pool: texts, quads, quads per text, share of quads with an implicit aspect (EA/IA), implicit opinion, both, neutral.
    python3 experiments/pool_stats.py          -> prints a table and writes outputs/pool_stats.json
Pools: gold train, the voted pool of the method (cv_<d>_vote), the GPT-4.1-mini labelled pool (ll_<d>_gpt) and the LLM pools ls_<d>_<labeller> that exist."""
import json
import os
import sys

sys.path.insert(0, "src")
from asqp_common import NULL, load_jsonl  # noqa: E402

GOLD = {"vi": "data/restaurant_v1/train.jsonl", "rest": "data/acos/rest/train.jsonl", "laptop": "data/acos/laptop/train.jsonl"}
LABELLERS = ["q14", "q32", "g7", "l8", "q32v", "ft"]


def stats(path):
    rows = load_jsonl(path)
    q = [x for r in rows for x in r["quads"]]
    n = max(1, len(q))
    ia = sum(x["aspect"] == NULL for x in q)
    io = sum(x["opinion"] == NULL for x in q)
    return {"texts": len(rows), "quads": len(q), "quads_per_text": round(len(q) / max(1, len(rows)), 2),
            "implicit_aspect_pct": round(100 * ia / n, 1), "implicit_opinion_pct": round(100 * io / n, 1),
            "ia_io_pct": round(100 * sum(x["aspect"] == NULL and x["opinion"] == NULL for x in q) / n, 1),
            "neutral_pct": round(100 * sum(x["polarity"] == "neutral" for x in q) / n, 1)}


out = {}
for d, gold in GOLD.items():
    pools = {"gold train": gold, "vote (method)": f"data/aug/cv_{d}_vote.jsonl", "GPT-4.1-mini": f"data/aug/ll_{d}_gpt.jsonl"}
    pools.update({f"ls {k}": f"data/aug/ls_{d}_{k}.jsonl" for k in LABELLERS})
    print(f"\n=== {d}: texts | quads | quads/text | implicit aspect % | implicit opinion % | IA-IO % | neutral %")
    for name, p in pools.items():
        if not os.path.exists(p):
            continue
        s = stats(p)
        out[f"{d}:{name}"] = s
        print(f"{name:14s} {s['texts']:6d} {s['quads']:6d} {s['quads_per_text']:5.2f} | {s['implicit_aspect_pct']:5.1f} {s['implicit_opinion_pct']:5.1f} {s['ia_io_pct']:5.1f} | {s['neutral_pct']:5.1f}")
os.makedirs("outputs", exist_ok=True)
json.dump(out, open("outputs/pool_stats.json", "w"), indent=1)
