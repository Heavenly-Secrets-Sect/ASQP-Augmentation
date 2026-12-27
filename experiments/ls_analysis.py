"""Study 1 (pre-registered 2026-12-21; family in notes/PREREG_llm_study_2026-12-20.md): which LLM labels the pool.
Arm ls_<d>_<labeller> = gold + LLM-labelled pool + ADA joint, text order, batch 8 x 2, lr 1e-4, seeds A (the proposed student's configuration).
PRIMARY: each arm vs the proposed method (cv_<d>_v2), two-sided Welch on per-seed test quad F1, Holm over ALL 18 comparisons of the family
(6 labellers x 3 datasets); arms that have not been run still count in the correction. SECONDARY (descriptive, uncorrected): arm vs the unaugmented model, P / R, F1 by implicit type.
The test set is decoded ONCE for the family: run this only when every arm of the family is in (use --allow-partial for a smoke check, which prints no tests).
    python3 experiments/ls_analysis.py [--allow-partial]
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
BASE = {"vi": "cf_none", "rest": "ac_rest_none", "laptop": "ac_laptop_none"}
PROP = {"vi": "cv_vi_v2", "rest": "cv_rest_v2", "laptop": "cv_laptop_v2"}
LAB = ["q14", "q32", "g7", "l8", "q4v", "ft"]  # q4v took the place of q32v: PREREG_study1_amendment_2026-12-26.md
TYPES = ["EA-EO", "EA-IO", "IA-EO", "IA-IO"]
partial = "--allow-partial" in sys.argv


def ada(d):
    return "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"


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
    d = S.mean(x) - S.mean(y)
    return d, d - h, d + h, stats.ttest_ind(x, y, equal_var=False).pvalue


M, bad, present, gpus = {}, [], {}, {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    runs = {"base": BASE[d], "prop": PROP[d], **{l: f"ls_{d}_{l}" for l in LAB}}
    for arm, run in runs.items():
        got = 0
        for s in A:
            p = f"outputs/{run}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                cfg = json.load(open(f"{p}/run_config.json")); a = cfg["args"]
            except FileNotFoundError:
                continue
            got += 1
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold)
                  and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows) and a["test_path"] == TEST[d])
            if arm in LAB:  # the arm's configuration: its own pool + ADA, text order, batch 8 x 2, lr 1e-4
                ok &= (a["aug_path"] == [f"data/aug/ls_{d}_{arm}.jsonl", ada(d)] and a.get("tuple_order") == "text" and int(a["batch_size"]) == 8
                       and int(a["grad_accum"]) == 2 and float(a["lr"]) == 1e-4)
            if d != "vi":
                ok &= a.get("lang") == "en" and a["model_name"] == "google-t5/t5-base"
            if not ok:
                bad.append(f"bad {p}")
            gpus[cfg.get("gpu", "?")] = gpus.get(cfg.get("gpu", "?"), 0) + 1
            M[(d, arm, s)] = score(rows)
        present[(d, arm)] = got
full = {k: v for k, v in present.items()}
missing = [f"{d}:{a} ({n}/5 seeds)" for (d, a), n in full.items() if n != 5]
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs) | GPUs:", gpus)
print("arms incomplete:", missing or "none")
if bad:
    sys.exit(1)
if missing and not partial:
    print("The family is not complete: no test is computed (pre-registered: test decoded once for the family). Use --allow-partial for a smoke check.")
    sys.exit(2)
if partial:
    sys.exit(0)

out, keys, ps = {}, [], []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    imp = lambda arm, t: S.mean(M[(d, arm, s)]["by_implicit_type"].get(t, {"f1": 0})["f1"] for s in A)  # noqa: E731
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | F1 " + " ".join(TYPES))
    for arm in ["base", "prop", *LAB]:
        x = f(arm)
        print(f"{arm:5s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} R {S.mean(f(arm, 'recall')):.1f} | " + " ".join(f"{imp(arm, t):5.1f}" for t in TYPES))
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x))}
    for l in LAB:
        r = welch(f(l), f("prop"))
        out[f"{d}:{l}-prop"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
        keys.append(f"{d}:{l}-prop"); ps.append(r[3])
        r2 = welch(f(l), f("base"))
        out[f"{d}:{l}-base"] = {"diff": r2[0], "ci": [r2[1], r2[2]], "p": r2[3]}
print("\nPRIMARY: arm - proposed method, Welch two-sided, Holm over", len(ps), "comparisons")
for k, pa in zip(keys, holm(ps)):
    r = out[k]; r["holm"] = pa
    print(f"  {k:18s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.2e}  Holm {pa:.2e}  -> {'REJECT H0' if pa < 0.05 else 'not rejected'}")
print("secondary (uncorrected): arm - unaugmented")
for d in TEST:
    for l in LAB:
        r = out[f"{d}:{l}-base"]
        print(f"  {d}:{l:5s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}")
json.dump(out, open("outputs/ls_scores.json", "w"), indent=1)
