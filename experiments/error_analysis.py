"""Error analysis for the paper: where the proposed student differs from the unaugmented model on the test sets.
Every unmatched gold quad (false negative) and every unmatched predicted quad (false positive) is assigned one type by
comparing it with the closest quad on the other side of the same review: the first element that differs among
category, aspect, opinion and polarity, or "missing" / "spurious" when the review has no counterpart. Counts are
averaged over the five seeds. Case studies: reviews where the proposed model is exactly right on most seeds and the
baseline wrong on most seeds (and the reverse), seed 42 shown.
    python3 experiments/error_analysis.py [--json out.json]
"""
import argparse
import collections
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl  # noqa: E402

A = [42, 123, 2024, 7, 99]
RUNS = {"vi": ("cf_none", "cv_vi_v2"), "rest": ("ac_rest_none", "cv_rest_v2"), "laptop": ("ac_laptop_none", "cv_laptop_v2")}
FIELDS = ["category", "aspect", "opinion", "polarity"]


def kind(q, others):
    """Type of an unmatched quad q given the quads of the other side in the same review."""
    if not others:
        return "missing/spurious"
    best = max(sorted(others), key=lambda o: sum(a == b for a, b in zip(q, o)))  # sorted: ties broken the same way on every run
    diff = [f for f, a, b in zip(FIELDS, q, best) if a != b]
    return diff[0] if len(diff) == 1 else ("two or more elements" if diff else "duplicate")


def errors(rows):
    fn, fp = collections.Counter(), collections.Counter()
    for r in rows:
        g, p = {tuple(q) for q in r["gold"]}, {tuple(q) for q in r["pred"]}
        for q in g - p:
            fn[kind(q, list(p - g))] += 1
        for q in p - g:
            fp[kind(q, list(g - p))] += 1
    return fn, fp


ap = argparse.ArgumentParser()
ap.add_argument("--json")
a = ap.parse_args()
out = {}
for d, (base, prop) in RUNS.items():
    out[d] = {}
    exact = {}
    for name, run in (("baseline", base), ("proposed", prop)):
        fns, fps, ex = [], [], collections.Counter()
        for s in A:
            rows = load_jsonl(f"outputs/{run}/seed_{s}/test_predictions.jsonl")
            fn, fp = errors(rows)
            fns.append(fn)
            fps.append(fp)
            for r in rows:
                ex[r["id"]] += {tuple(q) for q in r["gold"]} == {tuple(q) for q in r["pred"]}
        keys = sorted(set().union(*fns, *fps))
        out[d][name] = {"FN": {k: S.mean(c[k] for c in fns) for k in keys},
                        "FP": {k: S.mean(c[k] for c in fps) for k in keys}}
        exact[name] = ex
    print(f"\n=== {d}: errors per test set (mean over 5 seeds), FN = missed gold quads, FP = wrong predicted quads")
    print(f"{'type':22s} {'FN base':>8s} {'FN prop':>8s} {'FP base':>8s} {'FP prop':>8s}")
    for k in sorted(set(out[d]["baseline"]["FN"]) | set(out[d]["proposed"]["FN"])):
        v = [out[d][m][t].get(k, 0) for t in ("FN", "FP") for m in ("baseline", "proposed")]
        print(f"{k:22s} {v[0]:8.1f} {v[1]:8.1f} {v[2]:8.1f} {v[3]:8.1f}")
    rows42 = {r["id"]: r for r in load_jsonl(f"outputs/{prop}/seed_42/test_predictions.jsonl")}
    base42 = {r["id"]: r for r in load_jsonl(f"outputs/{base}/seed_42/test_predictions.jsonl")}
    wins = [i for i in rows42 if exact["proposed"][i] >= 4 and exact["baseline"][i] <= 1]
    losses = [i for i in rows42 if exact["baseline"][i] >= 4 and exact["proposed"][i] <= 1]
    out[d]["cases"] = {"proposed_right": len(wins), "baseline_right": len(losses),
                       "examples": [{"id": i, "text": rows42[i]["text"], "gold": rows42[i]["gold"],
                                     "baseline": base42[i]["pred"], "proposed": rows42[i]["pred"],
                                     "who": w} for w, ids in (("proposed", wins[:4]), ("baseline", losses[:2])) for i in ids]}
    print(f"reviews exactly right on >= 4/5 seeds for one model and <= 1/5 for the other: proposed {len(wins)}, baseline {len(losses)}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False)
