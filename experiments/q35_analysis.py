"""LLM student Qwen3.5-9B (registered in experiments/PREREG_qwen35_2026-12-27.md): LoRA in the code form, runs outputs/llm35/<d>_<arm>/seed_<s>.
Arms none (gold, 5 epochs) / prop (gold + pool labelled by the fine-tuned Qwen3.5-9B of part A + ADA joint, 1 epoch) / copy (size-matched copy of gold, 1 epoch), all in text order, greedy decoding.
PRIMARY per dataset: prop - none, two-sided Welch on per-seed test quad F1, Holm over the 3 datasets. KEY SECONDARY: prop - copy, Holm over the 3 datasets. Without correction: copy - none.
The test set is read ONCE, when all 45 runs are in (--allow-partial: audit only, prints no score).
    python3 experiments/q35_analysis.py [--allow-partial]
--mvpt: the added arm of experiments/PREREG_qwen35_mvp_labels_2026-12-28.md, PRIMARY prop - mvpt, KEY SECONDARY mvpt - none, without correction mvpt - copy; read once, when its 15 runs are in.
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

args = sys.argv[1:]
MVPT = "--mvpt" in args  # added arm: the voted pool of the MvP teachers instead of the own labels
A = [42, 123, 2024, 7, 99]
partial = "--allow-partial" in args
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
ARMS = ["none", "prop", "copy"] + (["mvpt"] if MVPT else [])
PAIRS = (("prop", "mvpt"), ("mvpt", "none"), ("mvpt", "copy")) if MVPT else (("prop", "none"), ("prop", "copy"), ("copy", "none"))
WANT_AUG = {"none": lambda d: [], "prop": lambda d: [f"data/aug/ls_{d}_ft.jsonl", "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"],
            "copy": lambda d: [f"data/aug/cp35_{d}_copy.jsonl"],
            "mvpt": lambda d: [f"data/aug/cv_{d}_vote.jsonl"] + WANT_AUG["prop"](d)[1:]}
WANT_EPOCHS = {"none": 5, "prop": 1, "copy": 1, "mvpt": 1}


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
            p = f"outputs/llm35/{d}_{arm}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                cfg = json.load(open(f"{p}/run_config.json")); a = cfg["args"]
            except FileNotFoundError:
                missing.append(p)
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a.get("backend") == "unsloth" and a.get("tuple_order") == "text" and a.get("profile") == "qwen35" and a.get("seed") == s and a.get("test_beams") == 1 and a.get("rank") == 32 and a.get("lora_alpha") == 16 and not a.get("max_steps") and not a.get("limit_test") and list(a.get("aug_path") or []) == WANT_AUG[arm](d) and a.get("epochs") == WANT_EPOCHS[arm])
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

out = {}
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    print(f"\n=== {d} (seeds {A}): test quad F1 mean ± sd | P / R")
    for arm in ARMS:
        x = f(arm)
        print(f"{arm:5s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} R {S.mean(f(arm, 'recall')):.1f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x))}
    for a1, a2 in PAIRS:
        r = welch(f(a1), f(a2)); out[f"{d}:{a1}-{a2}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
for name, (a1, a2) in zip(("PRIMARY", "KEY SECONDARY"), PAIRS):
    pair = f"{a1}-{a2}"
    print(f"\n{name}: {a1} - {a2}, Welch two-sided, Holm over 3 datasets")
    ks = [f"{d}:{pair}" for d in TEST]
    for k, pa in zip(ks, holm([out[k]["p"] if out[k]["p"] == out[k]["p"] else 1.0 for k in ks])):
        r = out[k]; r["holm"] = pa
        print(f"  {k:16s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}  Holm {pa:.3g}")
a1, a2 = PAIRS[2]
print(f"without correction: {a1} - {a2}")
for d in TEST:
    r = out[f"{d}:{a1}-{a2}"]; print(f"  {d:8s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}")
json.dump(out, open("outputs/q35_mvpt_scores.json" if MVPT else "outputs/q35_scores.json", "w"), indent=1)
