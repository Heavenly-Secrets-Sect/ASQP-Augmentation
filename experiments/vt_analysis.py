"""Round vt (pre-registered 2026-12-07): vote threshold of the consensus labels, >= 5/25 (lenient) and 25/25
(unanimous) vs the method's 13/25 (cv_<d>_v2), gold + vote pool + ADA joint, text order, batch 8 x 2, seeds A.
PRIMARY: each new threshold vs 13/25, two-sided Welch on per-seed test quad F1, Holm over the 6 comparisons
(2 thresholds x 3 datasets). SECONDARY (report only): F1 by implicit type, neutral-polarity F1, P / R.
The method stays 13/25 whatever the outcome. Seeds 7 and 99 of vt_vi_v5 and vt_laptop_v25 ran on Modal T4.
    python3 experiments/vt_analysis.py
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
ARMS = {"v5": ">= 5/25", "v13": "13/25 (method)", "v25": "25/25"}
TYPES = ["EA-EO", "EA-IO", "IA-EO", "IA-IO"]


def run(d, arm):
    return f"cv_{d}_v2" if arm == "v13" else f"vt_{d}_{arm}"


def aug(d, arm):
    ada = "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"
    return [f"data/aug/cv_{d}_vote.jsonl" if arm == "v13" else f"data/aug/vt_{d}_{arm}.jsonl", ada]


def holm(ps):
    order, adj, r_ = sorted(range(len(ps)), key=lambda i: ps[i]), [0] * len(ps), 0
    for r, i in enumerate(order):
        r_ = max(r_, min(1, (len(ps) - r) * ps[i]))
        adj[i] = r_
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
    for arm in ARMS:
        for s in A:
            p = f"outputs/{run(d, arm)}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                a = json.load(open(f"{p}/run_config.json"))["args"]
            except FileNotFoundError:
                bad.append(f"missing {p}")
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold)
                  and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a["test_path"] == TEST[d] and float(a["lr"]) == 1e-4 and a.get("tuple_order") == "text"
                  and int(a["batch_size"]) == 8 and int(a["grad_accum"]) == 2 and a["aug_path"] == aug(d, arm))
            if d != "vi":
                ok &= a.get("lang") == "en" and a["model_name"] == "google-t5/t5-base"
            if not ok:
                bad.append(f"bad {p}")
            M[(d, arm, s)] = score(rows)
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs)")
if bad:
    sys.exit(1)

out, keys, ps = {}, [], []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    sub = lambda arm, part, k: S.mean(M[(d, arm, s)][part].get(k, {"f1": 0})["f1"] for s in A)  # noqa: E731
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | F1 EA-EO EA-IO IA-EO IA-IO | neutral F1")
    for arm, name in ARMS.items():
        x = f(arm)
        print(f"{name:15s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} "
              f"R {S.mean(f(arm, 'recall')):.1f} | " + " ".join(f"{sub(arm, 'by_implicit_type', t):5.1f}" for t in TYPES)
              + f" | {sub(arm, 'by_polarity', 'neutral'):5.1f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x)),
                             "implicit": {t: sub(arm, "by_implicit_type", t) for t in TYPES},
                             "neutral": sub(arm, "by_polarity", "neutral")}
    for arm in ("v5", "v25"):
        diff, lo, hi, p = welch(f(arm), f("v13"))
        out[f"{d}:{arm}-v13"] = {"diff": diff, "ci": [lo, hi], "p": p}
        keys.append(f"{d}:{arm}-v13")
        ps.append(p)
print("\nPRIMARY: each threshold - 13/25, Welch two-sided, Holm over 6")
for k, pa in zip(keys, holm(ps)):
    r = out[k]
    r["holm"] = pa
    print(f"  {k:14s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.2e}  Holm {pa:.2e}  -> "
          f"{'REJECT H0' if pa < 0.05 else 'not rejected'}")
json.dump(out, open("outputs/vt_scores.json", "w"), indent=1)
