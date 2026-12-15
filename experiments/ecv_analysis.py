"""Round ecv (pre-registered 2026-12-08): Extract-Classify-ACOS with the vote pool only (ADA excluded by the
pairing-burden rule) on the official test.
PRIMARY: per dataset, vote-only (ecv_<d>_vote) vs baseline (ecm_<d>_none), two-sided Welch on per-seed test quad
F1 over the 10 seeds A + B, Holm over the 3 datasets. SECONDARY (descriptive): vote-only vs the method's data
(ecm_<d>_v2, seeds A); P / R. The Vi vote-only runs ran on Modal T4 (Kaggle sessions withdrawn), the rest on Kaggle T4.
    python3 experiments/ecv_analysis.py
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A, B = [42, 123, 2024, 7, 99], [11, 13, 17, 19, 23]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
TRAIN = {"vi": "data/restaurant_v1/train.jsonl", "rest": "data/acos/rest/train.jsonl", "laptop": "data/acos/laptop/train.jsonl"}
RUN = {"none": "ecm_{d}_none", "vote": "ecv_{d}_vote", "v2": "ecm_{d}_v2"}
SEEDS = {"none": A + B, "vote": A + B, "v2": A}
NAME = {"none": "M0 plain", "vote": "vote only", "v2": "vote + ADA"}


def aug(d, arm):
    ada = "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"
    return {"none": [], "vote": [f"data/aug/cv_{d}_vote.jsonl"], "v2": [f"data/aug/cv_{d}_vote.jsonl", ada]}[arm]


def holm(ps):
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def welch(x, y):
    vx, vy = S.variance(x) / len(x), S.variance(y) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.975, df) * (vx + vy) ** 0.5
    diff = S.mean(x) - S.mean(y)
    return diff, diff - h, diff + h, stats.ttest_ind(x, y, equal_var=False).pvalue


M, bad = {}, []
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm, run in RUN.items():
        for s in SEEDS[arm]:
            p = f"outputs/{run.format(d=d)}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                a = json.load(open(f"{p}/run_config.json"))["args"]
            except FileNotFoundError:
                bad.append(f"missing {p}")
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold)
                  and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a["test_path"] == TEST[d] and a["train_path"] == TRAIN[d]
                  and sorted(a.get("aug_path") or []) == sorted(aug(d, arm)) and a["lang"] == ("vi" if d == "vi" else "en"))
            if not ok:
                bad.append(f"bad {p}")
            M[(d, arm, s)] = score(rows)["quad"]
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs)")
if bad:
    sys.exit(1)

out, ps = {}, []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)][k] for s in SEEDS[arm]]  # noqa: E731
    print(f"\n=== {d} (Extract-Classify): test quad F1 mean ± sd | P / R")
    for arm in RUN:
        x = f(arm)
        print(f"{NAME[arm]:10s} n={len(x):2d} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} "
              f"R {S.mean(f(arm, 'recall')):.1f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(SEEDS[arm], x))}
    for a1, a2 in (("vote", "none"), ("vote", "v2")):
        diff, lo, hi, p = welch(f(a1), f(a2))
        out[f"{d}:{a1}-{a2}"] = {"diff": diff, "ci": [lo, hi], "p": p}
    ps.append(out[f"{d}:vote-none"]["p"])
print("\nPRIMARY: vote only vs M0 plain, Welch two-sided, Holm over 3 datasets")
for d, pa in zip(TEST, holm(ps)):
    r = out[f"{d}:vote-none"]
    r["holm"] = pa
    print(f"  {d:6s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.2e}  Holm {pa:.2e}  -> "
          f"{'REJECT H0' if pa < 0.05 else 'not rejected'}")
print("secondary (descriptive, uncorrected): vote only - vote + ADA (seeds A + B vs A)")
for d in TEST:
    r = out[f"{d}:vote-v2"]
    print(f"  {d:6s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.4f}")
json.dump(out, open("outputs/ecv_quad_scores.json", "w"), indent=1)
