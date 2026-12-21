"""Study 3 (pre-registered 2026-12-21, experiments/PREREG_llm_study_2026-12-21_approved.md): does the instruction format matter for the seq2seq student?
Arms pi_<d>_none / pi_<d>_prop = the Paraphrase student (ViT5-base on Vi, T5-base on ACOS) with the fixed instruction prefix (--instruction nl), seeds A.
PRIMARY: pi_prop vs pi_none, two-sided Welch on per-seed test quad F1, Holm over the 3 datasets (does the gain of the augmented data survive the instruction format).
SECONDARY (descriptive, uncorrected): pi_none vs the bare unaugmented model (cf_none / ac_<d>_none); pi_prop vs the bare proposed method (cv_<d>_v2); F1 by implicit type.
The test set is read once, when all 30 runs are in.   python3 experiments/pi_analysis.py
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
REF = {"vi": ("cf_none", "cv_vi_v2"), "rest": ("ac_rest_none", "cv_rest_v2"), "laptop": ("ac_laptop_none", "cv_laptop_v2")}
TYPES = ["EA-EO", "EA-IO", "IA-EO", "IA-IO"]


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


M, bad, gpus = {}, [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    runs = {"inone": f"pi_{d}_none", "iprop": f"pi_{d}_prop", "base": REF[d][0], "prop": REF[d][1]}
    for arm, run in runs.items():
        for s in A:
            p = f"outputs/{run}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                cfg = json.load(open(f"{p}/run_config.json")); a = cfg["args"]
            except FileNotFoundError:
                bad.append(f"missing {p}")
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows) and a["test_path"] == TEST[d])
            if arm in ("inone", "iprop"):
                ok &= a.get("instruction") == "nl" and float(a["lr"]) == 1e-4
                ok &= (a["aug_path"] == [f"data/aug/cv_{d}_vote.jsonl", ada(d)] and a.get("tuple_order") == "text" and int(a["batch_size"]) == 8 and int(a["grad_accum"]) == 2) if arm == "iprop" else not a.get("aug_path")
            else:
                ok &= a.get("instruction", "none") == "none"
            if d != "vi":
                ok &= a.get("lang") == "en" and a["model_name"] == "google-t5/t5-base"
            if not ok:
                bad.append(f"bad {p}")
            gpus[cfg.get("gpu", "?")] = gpus.get(cfg.get("gpu", "?"), 0) + 1
            M[(d, arm, s)] = score(rows)
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs) | GPUs:", gpus)
if bad:
    sys.exit(1)
out, ps = {}, []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    imp = lambda arm, t: S.mean(M[(d, arm, s)]["by_implicit_type"].get(t, {"f1": 0})["f1"] for s in A)  # noqa: E731
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | F1 " + " ".join(TYPES))
    for arm, name in (("base", "bare none"), ("inone", "instr none"), ("prop", "bare prop"), ("iprop", "instr prop")):
        x = f(arm)
        print(f"{name:11s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} R {S.mean(f(arm, 'recall')):.1f} | " + " ".join(f"{imp(arm, t):5.1f}" for t in TYPES))
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x))}
    for a1, a2 in (("iprop", "inone"), ("inone", "base"), ("iprop", "prop")):
        r = welch(f(a1), f(a2)); out[f"{d}:{a1}-{a2}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
    ps.append(out[f"{d}:iprop-inone"]["p"])
print("\nPRIMARY: instr prop - instr none, Welch two-sided, Holm over 3 datasets")
for d, pa in zip(TEST, holm(ps)):
    r = out[f"{d}:iprop-inone"]; r["holm"] = pa
    print(f"  {d:6s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.2e}  Holm {pa:.2e}  -> {'REJECT H0' if pa < 0.05 else 'not rejected'}")
print("secondary (uncorrected): format effect on the unaugmented model, instr prop vs bare prop")
for d in TEST:
    for k in ("inone-base", "iprop-prop"):
        r = out[f"{d}:{k}"]; print(f"  {d:6s} {k:11s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}")
json.dump(out, open("outputs/pi_scores.json", "w"), indent=1)
