"""Study 2 (pre-registered, notes/PREREG_llm_study_2026-12-20.md): the INLG recipe (Gemma-7B + LoRA, Unsloth backend) as the student.
Arms none / prop (gold + vote + ADA joint, text order) / copy (size-matched copy of gold, text order) on Vi, Rest, Laptop, outputs/llm/<d>_<arm>/seed_<s>.
Seeds so far 42 and 123 (the other three of the pre-registered five follow once the hours per run are known); the family and the Holm correction stay those of the five-seed registration.
PRIMARY per dataset: prop vs none, two-sided Welch on per-seed test quad F1, Holm over the 3 datasets. SECONDARY: prop vs copy; copy vs none (uncorrected).
The test set is read ONCE, when every planned run is in (--allow-partial: audit only, no tests). With n = 2 seeds per arm the tests have almost no power: read the effect sizes, not the p-values.
    python3 experiments/li_analysis.py [--allow-partial] [--seeds 42,123]
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

args = sys.argv[1:]
A = [int(s) for s in args[args.index("--seeds") + 1].split(",")] if "--seeds" in args else [42, 123]
partial = "--allow-partial" in args
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
ARMS = ["none", "prop", "copy"]
WANT_AUG = {"none": lambda d: [], "prop": lambda d: [f"data/aug/cv_{d}_vote.jsonl", "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"],
            "copy": lambda d: [f"data/aug/cp_{d}_copy.jsonl"]}
WANT_ORDER = {"none": "gold", "prop": "text", "copy": "text"}


def holm(ps):
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def welch(x, y):
    vx, vy = S.variance(x) / len(x), S.variance(y) / len(y)
    if vx + vy == 0:
        return S.mean(x) - S.mean(y), float("nan"), float("nan"), float("nan")
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.975, df) * (vx + vy) ** 0.5
    d = S.mean(x) - S.mean(y)
    return d, d - h, d + h, stats.ttest_ind(x, y, equal_var=False).pvalue


M, bad, missing, gpus = {}, [], [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm in ARMS:
        for s in A:
            p = f"outputs/llm/{d}_{arm}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                cfg = json.load(open(f"{p}/run_config.json")); a = cfg["args"]
            except FileNotFoundError:
                missing.append(p)
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a.get("backend") == "unsloth" and a.get("tuple_order") == WANT_ORDER[arm] and list(a.get("aug_path") or []) == WANT_AUG[arm](d) and int(a.get("epochs", 5)) == 5)
            if not ok:
                bad.append(f"bad {p}")
            gpus[cfg.get("gpu", "?")] = gpus.get(cfg.get("gpu", "?"), 0) + 1
            M[(d, arm, s)] = score(rows)
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs) | GPUs:", gpus)
print("missing runs:", len(missing), missing[:20])
if bad:
    sys.exit(1)
if missing and not partial:
    print("Not every planned run is in: no test is computed. Use --allow-partial for an audit only.")
    sys.exit(2)
if partial:
    sys.exit(0)

out, ps, keys = {}, [], []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    print(f"\n=== {d} (seeds {A}): test quad F1 mean ± sd | P / R")
    for arm in ARMS:
        x = f(arm)
        print(f"{arm:5s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} R {S.mean(f(arm, 'recall')):.1f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x))}
    for a1, a2 in (("prop", "none"), ("prop", "copy"), ("copy", "none")):
        r = welch(f(a1), f(a2)); out[f"{d}:{a1}-{a2}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
    keys.append(f"{d}:prop-none"); ps.append(out[f"{d}:prop-none"]["p"])
print("\nPRIMARY: prop - none, Welch two-sided, Holm over 3 datasets")
for k, pa in zip(keys, holm([p if p == p else 1.0 for p in ps])):
    r = out[k]; r["holm"] = pa
    print(f"  {k:16s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}  Holm {pa:.3g}")
print("secondary (uncorrected): prop - copy, copy - none")
for d in TEST:
    for k in ("prop-copy", "copy-none"):
        r = out[f"{d}:{k}"]; print(f"  {d}:{k:10s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}")
json.dump(out, open("outputs/li_scores.json", "w"), indent=1)
