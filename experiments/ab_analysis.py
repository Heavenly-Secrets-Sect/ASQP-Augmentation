"""Round ab (pre-registered 2026-12-08): leave-one-out ablation of the final method on the official test.
Full method = cv_<d>_v2 (gold + 25-view majority vote of 5 MvP teachers + ADA joint, text order, batch 8 x 2, lr 1e-4).
Each arm changes ONE component, seeds A (42 123 2024 7 99): noada (vote only), t1 (one MvP teacher), deford (default
quad order, no --tuple_order text), plain (vote of 5 plain gold-order teachers, the v1 pool, + ADA).
PRIMARY: per dataset, each arm vs the full method, two-sided Welch on per-seed test quad F1, Holm over the 4 arms
within the dataset. SECONDARY (report only): P / R and F1 by implicit type.
Runs came from three platforms (Kaggle T4 via the bot, offline T4 x2, offline RTX Pro 6000); same commands and seeds.
    python3 experiments/ab_analysis.py
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
ARMS = ["noada", "t1", "deford", "plain"]
TYPES = ["EA-EO", "EA-IO", "IA-EO", "IA-IO"]


def ada(d):
    return "data/aug/ada_joint.jsonl" if d == "vi" else f"data/aug/acos_{d}_ada_joint.jsonl"


def spec(d, arm):
    """(run folder, expected aug_path list, expected tuple_order)."""
    vote = f"data/aug/cv_{d}_vote.jsonl"
    if arm == "full":
        return f"cv_{d}_v2", [vote, ada(d)], "text"
    run = f"ab_{d}_{arm}"
    return run, {"noada": [vote], "t1": [f"data/aug/ab_{d}_t1.jsonl", ada(d)], "deford": [vote, ada(d)],
                 "plain": [("data/aug/cf_ens_full.jsonl" if d == "vi" else f"data/aug/ac_{d}_ens.jsonl"), ada(d)]}[arm], \
        ("gold" if arm == "deford" else "text")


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


M, bad, gpus = {}, [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm in ["full", *ARMS]:
        run, want_aug, want_order = spec(d, arm)
        for s in A:
            p = f"outputs/{run}/seed_{s}"
            try:
                rows = load_jsonl(f"{p}/test_predictions.jsonl")
                cfg = json.load(open(f"{p}/run_config.json")); a = cfg["args"]
            except FileNotFoundError:
                bad.append(f"missing {p}")
                continue
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold)
                  and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a["test_path"] == TEST[d] and float(a["lr"]) == 1e-4 and int(a["batch_size"]) == 8
                  and int(a["grad_accum"]) == 2 and a["aug_path"] == want_aug and a.get("tuple_order", "gold") == want_order)
            if d != "vi":
                ok &= a.get("lang") == "en" and a["model_name"] == "google-t5/t5-base"
            if not ok:
                bad.append(f"bad {p}")
            gpus[cfg.get("gpu", "?")] = gpus.get(cfg.get("gpu", "?"), 0) + 1
            M[(d, arm, s)] = score(rows)
print("AUDIT:", "clean" if not bad else bad, f"({len(M)} runs)", "| GPUs:", gpus)
if bad:
    sys.exit(1)

out, keys, ps = {}, [], []
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    imp = lambda arm, t: S.mean(M[(d, arm, s)]["by_implicit_type"].get(t, {"f1": 0})["f1"] for s in A)  # noqa: E731
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | F1 " + " ".join(TYPES))
    for arm in ["full", *ARMS]:
        x = f(arm)
        print(f"{arm:7s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.1f} R {S.mean(f(arm, 'recall')):.1f} | "
              + " ".join(f"{imp(arm, t):5.1f}" for t in TYPES))
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x)), "implicit": {t: imp(arm, t) for t in TYPES}}
    res = [welch(f(arm), f("full")) for arm in ARMS]
    for arm, r, pa in zip(ARMS, res, holm([r[3] for r in res])):
        out[f"{d}:{arm}-full"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3], "holm": pa}
        print(f"  {arm:7s} - full {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]  p {r[3]:.2e}  Holm {pa:.2e}  -> "
              f"{'REJECT H0' if pa < 0.05 else 'not rejected'}")
json.dump(out, open("outputs/ab_scores.json", "w"), indent=1)
