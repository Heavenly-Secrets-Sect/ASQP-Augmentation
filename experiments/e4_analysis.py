"""Study E4 (experiments/PREREG_e4_pool_english_2026-12-26.md): gold + ADA with and without the voted pool, ACOS, 18 seeds per arm.
PRIMARY: with (cv_<d>_v2) minus without (e4_<d>_ada), two-sided Welch on per-seed test quad F1, Holm over the 2 datasets.
Scores nothing until all 36 new runs are in and the audit is clean.
    python3 experiments/e4_analysis.py [--audit]     --audit: only check the files, no score
"""
import collections
import json
import os
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
B = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
NEW = os.environ.get("E4_NEW", "outputs")  # another folder only to test this script on made-up runs
aug = lambda d: [f"data/aug/acos_{d}_ada_joint.jsonl"]  # noqa: E731
ARMS = {  # run name, seeds, augmented files, quad order, batch x accumulation
    "with": ("outputs/cv_{d}_v2", A + B, lambda d: [f"data/aug/cv_{d}_vote.jsonl"] + aug(d), "text", (8, 2)),
    "without": (NEW + "/e4_{d}_ada", A + B, aug, "text", (8, 2)),
    "none": ("outputs/ac_{d}_none", A + B, lambda d: [], "gold", (16, 1)),
    "copy": ("outputs/cp_{d}_copy", A + B, lambda d: [f"data/aug/cp_{d}_copy.jsonl"], "text", (8, 2)),
    "without, gold order": ("outputs/al_{d}_ada_joint", A, aug, "gold", (8, 2))}
FIXED = {"model_name": "google-t5/t5-base", "lang": "en", "epochs": 20, "max_steps": 0, "patience": 5, "lr": 1e-4, "weight_decay": 0.0, "warmup_ratio": 0.0,
         "max_source_len": 256, "max_target_len": 384, "gen_max_len": 384, "num_beams": 1, "fp16": False, "aug_stage": "mixed", "views": 1, "order_mode": None, "limit": 0}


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


ROWS, CFG, missing, bad = {}, {}, [], []
for d in ("rest", "laptop"):
    test = f"data/acos/{d}/test.jsonl"
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(test)}
    sha = {}
    for arm, (run, seeds, files, order, batch) in ARMS.items():
        for s in seeds:
            p = f"{run.format(d=d)}/seed_{s}"
            try:
                rows, c = load_jsonl(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
            except FileNotFoundError:
                missing.append(p)
                continue
            a, why = c["args"], []
            if len(rows) != len(gold) or {r["id"] for r in rows} != set(gold) or any({tuple(q) for q in r["gold"]} != gold[r["id"]] for r in rows):
                why.append("test reviews or gold quads differ")
            if a["aug_path"] != files(d) or a["train_path"] != f"data/acos/{d}/train.jsonl" or a["dev_path"] != f"data/acos/{d}/dev.jsonl" or a["test_path"] != test:
                why.append("data files")
            if (a["tuple_order"], a["batch_size"], a["grad_accum"]) != (order, *batch):
                why.append("quad order or batch size")
            why += [f"{k}={a.get(k)}" for k, v in FIXED.items() if a.get(k, v) != v]
            if a.get("instruction", "none") != "none" or c["seed"] != s:
                why.append("instruction or seed")
            if "T4" not in c["gpu"] or c["versions"]["transformers"] != "4.57.6":
                why.append(f"{c['gpu']}, transformers {c['versions']['transformers']}")
            for f, h in c["data_sha256"].items():
                if sha.setdefault(f, h) != h:
                    why.append(f"{f} has another content")
            if why:
                bad.append(f"{p}: {'; '.join(why)}")
            ROWS[d, arm, s], CFG[d, arm, s] = rows, c
print(f"AUDIT: {len(ROWS)} runs read, {len(missing)} missing, {len(bad)} with a problem")
for k, n in collections.Counter(p.rsplit("/", 1)[0] for p in missing).items():
    print(f"  missing {n:2d} of {k}")
for b in bad:
    print("  bad", b)
if "--audit" in sys.argv:
    sys.exit(0)
if missing or bad:
    print("No score is computed before every run is in and the audit is clean.")
    sys.exit(1)

M = {k: score(r)["quad"] for k, r in ROWS.items()}
out, ps = {}, []
for d in ("rest", "laptop"):
    v = lambda arm, k="f1", seeds=None: [M[d, arm, s][k] for s in (seeds or ARMS[arm][1])]  # noqa: E731
    print(f"\n=== {d}: test quad F1, mean ± sd | P / R | mean optimiser steps")
    for arm in ARMS:
        x, st = v(arm), S.mean(CFG[d, arm, s]["optimizer_steps"] for s in ARMS[arm][1])
        print(f"{arm:20s} n {len(x):2d}  {S.mean(x):6.2f} ± {S.stdev(x):.2f} | {S.mean(v(arm, 'precision')):.1f} / {S.mean(v(arm, 'recall')):.1f} | {st:,.0f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "steps": st, "seeds": dict(zip(ARMS[arm][1], x))}
    for x, y, seeds in (("with", "without", None), ("without", "none", None), ("without", "copy", None), ("without", "without, gold order", A)):
        diff, lo, hi, p = welch(v(x, seeds=seeds), v(y, seeds=seeds))
        out[f"{d}:{x} - {y}"] = {"diff": diff, "ci": [lo, hi], "p": p}
    ps.append(out[f"{d}:with - without"]["p"])
print("\nPRIMARY: with minus without the pool, two-sided Welch, Holm over 2 datasets")
for d, h in zip(("rest", "laptop"), holm(ps)):
    r = out[f"{d}:with - without"]
    r["holm"] = h
    print(f"  {d:6s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.2e}  Holm {h:.2e}  -> {'difference' if h < 0.05 else 'no difference detected'}")
print("DESCRIPTIVE (uncorrected)")
for k, r in out.items():
    if " - " in k and "holm" not in r:
        print(f"  {k:42s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]")
if NEW == "outputs":
    json.dump(out, open("outputs/e4_quad_scores.json", "w"), indent=1)
