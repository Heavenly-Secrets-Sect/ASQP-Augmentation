"""The complete method (quads in text order) with the released Paraphrase code on ACOS (registered in experiments/PREREG_orig_textorder_2027-01-01.md): runs outputs/op_<d>_propt/seed_<s> against the earlier arms.
PRIMARY per dataset: propt - none, two-sided Welch on per-seed test quad F1, Holm over the 2 datasets. Secondary, uncorrected: propt - copy, propt - prop. Descriptive: intervals over resampled test reviews.
F1 as in experiments/orig_analysis.py (exact quads as sets, spaces removed). Read ONCE, when all 10 propt runs are in.
    python3 experiments/orig_textorder_analysis.py [--allow-partial]     # --allow-partial: audit only, no score
"""
import json
import re
import statistics as S
import sys

import numpy as np
from scipy import stats

A = [42, 123, 2024, 7, 99]
N = {("rest", "none"): 1530, ("rest", "prop"): 15155, ("rest", "copy"): 15155, ("rest", "propt"): 15155, ("laptop", "none"): 2934, ("laptop", "prop"): 30085, ("laptop", "copy"): 30085, ("laptop", "propt"): 30085}
AUG = {"none": [], "prop": ["data/aug/cv_{}_vote.jsonl", "data/aug/acos_{}_ada_joint.jsonl"], "copy": ["data/aug/cp_{}_copy.jsonl"]}
AUG["propt"] = AUG["prop"]
load = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
key = lambda q: tuple(re.sub(r"\s+", "", x) for x in q)
cat = lambda c: c.lower().replace("#", " ")
bad, missing, C = [], [], {}
for (d, a), n in N.items():
    gold = {x["id"]: {(cat(q["category"]), q["aspect"], q["opinion"], q["polarity"]) for q in x["quads"]} for x in load(f"data/acos/{d}/test.jsonl")}
    for s in A:
        p = f"outputs/op_{d}_{a}/seed_{s}"
        try:
            R, c = load(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
        except FileNotFoundError:
            missing.append(p); continue
        v = c["versions"]
        if not (len(R) == len(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in R) and {r["id"] for r in R} == set(gold) and c["seed"] == s and c["limit"] == 0 and c["n_train"] == n
                and c["arm"] == a and c["aug_path"] == [x.format(d) for x in AUG[a]] and c["code"].startswith("ce4d4a51") and v["transformers"] == "4.0.0" and v["pytorch_lightning"] == "0.8.1"
                and v["torch"].startswith("2.8.0") and "RTX PRO 6000" in c["gpu"] and sum(bool(r["output"].strip()) for r in R) > 0.95 * len(R)):
            bad.append(p)
        row = []
        for r in sorted(R, key=lambda r: str(r["id"])):
            x, y = {key(q) for q in r["gold"]}, {key(q) for q in r["pred"]}
            row.append((len(x & y), len(y) + len(x)))
        C.setdefault((d, a), []).append(row)
print("AUDIT:", "clean" if not bad else f"BAD {bad}", f"({sum(map(len, C.values()))} runs) | missing {len(missing)}", missing)
if missing or bad or "--allow-partial" in sys.argv:
    raise SystemExit(0)
C = {k: np.array(v, float) for k, v in C.items()}
F = {k: (200 * v[:, :, 0].sum(1) / v[:, :, 1].sum(1)).tolist() for k, v in C.items()}
rng, B, K = np.random.default_rng(0), 10000, 20


def test(d, a, b):
    t = stats.ttest_ind(F[d, a], F[d, b], equal_var=False); ci = t.confidence_interval()
    m = C[d, a].shape[1]; rv, bo = [], []
    r = lambda M: np.take_along_axis(M, rng.integers(0, 5, (5, B)), 0).mean(0)
    for _ in range(K):
        w = rng.multinomial(m, [1 / m] * m, size=B).astype(float).T
        fa, fb = (200 * (x[:, :, 0] @ w) / (x[:, :, 1] @ w) for x in (C[d, a], C[d, b]))
        rv.append(fa.mean(0) - fb.mean(0)); bo.append(r(fa) - r(fb))
    q = lambda z: [round(float(u), 2) for u in np.percentile(np.concatenate(z), [2.5, 97.5])]
    return S.mean(F[d, a]) - S.mean(F[d, b]), ci.low, ci.high, t.pvalue, q(rv), q(bo)


for k, v in F.items():
    print(f"{k[0]:6s} {k[1]}: {S.mean(v):.2f} ± {S.stdev(v):.2f} {[round(x, 2) for x in v]}")
P = {d: test(d, "propt", "none") for d in ("rest", "laptop")}
lo, hi = sorted(P, key=lambda d: P[d][3]); H = {lo: min(1, 2 * P[lo][3])}; H[hi] = max(H[lo], P[hi][3])
for d, x in P.items():
    print(f"PRIMARY   {d:6s} propt - none {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}] p {x[3]:.3g} Holm {H[d]:.3g} | reviews {x[4]} | seeds and reviews {x[5]}")
for d in P:
    for b in ("copy", "prop"):
        x = test(d, "propt", b)
        print(f"secondary {d:6s} propt - {b} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}] p {x[3]:.3g} | reviews {x[4]} | seeds and reviews {x[5]}")
json.dump({"f1": {f"{d}:{a}": v for (d, a), v in F.items()}, "primary": {d: [*P[d][:4], H[d]] for d in P}}, open("outputs/orig_textorder_scores.json", "w"), indent=1)
