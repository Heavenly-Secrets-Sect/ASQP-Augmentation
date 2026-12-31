"""The released Paraphrase code on ACOS with and without the augmented data (registered in experiments/PREREG_orig_paraphrase_2026-12-31.md): runs outputs/op_<d>_<none|prop>/seed_<s>.
PRIMARY per dataset: prop - none, two-sided Welch on per-seed test quad F1, Holm over the 2 datasets. Descriptive: the released scorer; none against the own unaugmented model and the published scores.
F1: exact match of quads as sets, spaces removed on both sides, because the decoder of transformers 4.0 joins punctuation ("don't" for "do n't"). Read ONCE, when all 20 runs are in.
    python3 experiments/orig_analysis.py [--allow-partial]     # --allow-partial: audit only, no score
"""
import json
import re
import statistics as S
import sys

from scipy import stats

A = [42, 123, 2024, 7, 99]
WANT = {("rest", "none"): 1530, ("rest", "prop"): 15155, ("laptop", "none"): 2934, ("laptop", "prop"): 30085}
load = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
key = lambda q: tuple(re.sub(r"\s+", "", x) for x in q)
cat = lambda c: c.lower().replace("#", " ")
bad, missing, F, rel, gpus = [], [], {}, {}, {}
for (d, a), n in WANT.items():
    gold = {x["id"]: {(cat(q["category"]), q["aspect"], q["opinion"], q["polarity"]) for q in x["quads"]} for x in load(f"data/acos/{d}/test.jsonl")}
    for s in A:
        p = f"outputs/op_{d}_{a}/seed_{s}"
        try:
            R, c = load(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
        except FileNotFoundError:
            missing.append(p); continue
        gpus[c["gpu"]] = gpus.get(c["gpu"], 0) + 1
        aug = [] if a == "none" else [f"data/aug/cv_{d}_vote.jsonl", f"data/aug/acos_{d}_ada_joint.jsonl"]
        v = c["versions"]
        ok = (len(R) == len(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in R) and {r["id"] for r in R} == set(gold) and c["seed"] == s and c["limit"] == 0 and c["n_train"] == n and c["aug_path"] == aug
              and c["code"].startswith("ce4d4a51") and v["transformers"] == "4.0.0" and v["pytorch_lightning"] == "0.8.1" and "RTX PRO 6000" in c["gpu"] and sum(bool(r["output"].strip()) for r in R) > 0.95 * len(R))
        if not ok:
            bad.append(p)
        tp = pr = g = 0
        for r in R:
            x, y = {key(q) for q in r["gold"]}, {key(q) for q in r["pred"]}
            tp += len(x & y); pr += len(y); g += len(x)
        F.setdefault((d, a), []).append((200 * tp / (pr + g), 100 * tp / max(pr, 1), 100 * tp / g)); rel.setdefault((d, a), []).append(100 * c["released_scorer"]["f1"])
print("AUDIT:", "clean" if not bad else f"BAD {bad}", f"({sum(map(len, F.values()))} runs) | GPUs: {gpus} | missing {len(missing)}", missing)
if missing or bad or "--allow-partial" in sys.argv:
    raise SystemExit(0)
res = {}
for d in ("rest", "laptop"):
    for a in ("none", "prop"):
        z = [S.mean(x[i] for x in F[d, a]) for i in range(3)]
        print(f"{d:6s} {a}: F1 {z[0]:.2f} ± {S.stdev(x[0] for x in F[d, a]):.2f} | P {z[1]:.1f} R {z[2]:.1f} | released scorer {S.mean(rel[d, a]):.2f} | seeds {[round(x[0], 2) for x in F[d, a]]}")
    x, y = [q[0] for q in F[d, "prop"]], [q[0] for q in F[d, "none"]]
    t = stats.ttest_ind(x, y, equal_var=False); ci = t.confidence_interval()
    res[d] = (S.mean(x) - S.mean(y), ci.low, ci.high, t.pvalue)
hi = sorted(res, key=lambda d: res[d][3]); holm = {hi[0]: min(1, 2 * res[hi[0]][3])}; holm[hi[1]] = max(holm[hi[0]], res[hi[1]][3])
print("PRIMARY prop - none:")
for d, (m, lo, up, p) in res.items():
    print(f"  {d:6s} {m:+.2f} [{lo:+.2f}, {up:+.2f}] p {p:.3g} Holm {holm[d]:.3g}")
json.dump({"f1": {f"{d}:{a}": v for (d, a), v in F.items()}, "released": {f"{d}:{a}": v for (d, a), v in rel.items()}, "primary": {d: [*v, holm[d]] for d, v in res.items()}}, open("outputs/orig_scores.json", "w"), indent=1)
