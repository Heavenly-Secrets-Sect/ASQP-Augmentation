"""Code-versus-text ablation (pre-registered, experiments/PREREG_code_vs_text_2026-12-25.md): Gemma-7B + LoRA on gold data, the code form of the prompt and the target
(outputs/llm/<d>_none, runs of Study 2) against the same content in plain text (outputs/llm/<d>_none_text). Five seeds per arm, Vi, Rest, Laptop.
PRIMARY per dataset: code - text, two-sided Welch on per-seed test quad F1, Holm over the 3 datasets. Precision, recall, invalid lines and time are descriptive.
The test scores of the text arm are read ONCE, when all 15 runs are in (--allow-partial: audit only, nothing is scored).
    python3 experiments/ct_analysis.py [--allow-partial]
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

SEEDS = [42, 123, 2024, 7, 99]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
ARMS = {"code": ("none", "gemma"), "text": ("none_text", "gemma_text")}
MAY_DIFFER = {"profile", "model", "out_dir", "max_len", "max_new_tokens", "force", "cache_dir"}  # max_len / max_new_tokens follow one rule from the training targets
ADDED = {"element_orders": 0, "lora_alpha": 0}  # options added to llm/inlg.py after the code runs; 0 = the earlier behaviour (no field orders, alpha = twice the rank)
SAME_VERSION = ("torch", "transformers", "tokenizers", "peft", "unsloth")


def holm(ps):
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def welch(x, y):
    vx, vy = S.variance(x) / len(x), S.variance(y) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h, d = stats.t.ppf(0.975, df) * (vx + vy) ** 0.5, S.mean(x) - S.mean(y)
    return d, d - h, d + h, stats.ttest_ind(x, y, equal_var=False).pvalue


runs, bad, missing, seen = {}, [], [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm, (folder, profile) in ARMS.items():
        for s in SEEDS:
            p = f"outputs/llm/{d}_{folder}/seed_{s}"
            try:
                rows, cfg = load_jsonl(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
            except FileNotFoundError:
                missing.append(p)
                continue
            a = cfg["args"]
            checks = {"test rows": len(rows) == len(gold) and {r["id"] for r in rows} == set(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows),
                      "run": (a["profile"], a["dataset"], a["seed"]) == (profile, d, s), "gpu": "RTX PRO 6000" in (cfg["gpu"] or ""), "truncated": cfg["truncated"] == 0}
            bad += [f"{p}: {k}" for k, ok in checks.items() if not ok]
            seen[f"{arm}: {cfg['gpu']}, " + ", ".join(f"{k} {v}" for k, v in cfg["versions"].items())] = seen.get(f"{arm}: {cfg['gpu']}, " + ", ".join(f"{k} {v}" for k, v in cfg["versions"].items()), 0) + 1
            runs[(d, arm, s)] = (rows, cfg)
    for s in SEEDS:  # the two arms of a seed differ in nothing but the form
        if (d, "code", s) in runs and (d, "text", s) in runs:
            c, t = runs[(d, "code", s)][1], runs[(d, "text", s)][1]
            diff = [k for k in sorted(set(c["args"]) | set(t["args"])) if k not in MAY_DIFFER and c["args"].get(k, ADDED.get(k)) != t["args"].get(k, ADDED.get(k))]
            diff += [k for k in ("n_train_total", "optimizer_steps", "data_sha256") if c[k] != t[k]]
            diff += [k for k in SAME_VERSION if c["versions"].get(k, "").split("+")[0] != t["versions"].get(k, "").split("+")[0]]
            bad += [f"{d} seed {s}: code and text runs differ in {k}" for k in diff]
print("AUDIT:", "clean" if not bad else "\n  ".join(["problems"] + bad), f"({len(runs)} of 30 runs)")
for k, n in seen.items():
    print(f"  {n:2d} x {k}")
print("missing runs:", len(missing), missing[:20])
if bad:
    sys.exit(1)
if "--allow-partial" in sys.argv:
    sys.exit(0)
if missing:
    print("Not every planned run is in: nothing is scored. Use --allow-partial for an audit only.")
    sys.exit(2)

out, ps = {}, []
for d in TEST:
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | reviews with an invalid line | train / test min per run")
    f1 = {}
    for arm in ARMS:
        sc = [score(runs[(d, arm, s)][0])["quad"] for s in SEEDS]
        cf = [runs[(d, arm, s)][1] for s in SEEDS]
        f1[arm] = [x["f1"] for x in sc]
        inv = S.mean(sum(r["n_invalid"] > 0 for r in runs[(d, arm, s)][0]) for s in SEEDS)
        o = {"mean": S.mean(f1[arm]), "sd": S.stdev(f1[arm]), "p": S.mean(x["precision"] for x in sc), "r": S.mean(x["recall"] for x in sc), "invalid_reviews": inv,
             "train_min": S.mean(c["seconds_train"] for c in cf) / 60, "test_min": S.mean(c["seconds_test"] for c in cf) / 60, "seeds": dict(zip(SEEDS, f1[arm]))}
        print(f"{arm:5s} {o['mean']:6.2f} ± {o['sd']:.2f} | {o['p']:.1f} / {o['r']:.1f} | {inv:.1f} | {o['train_min']:.1f} / {o['test_min']:.1f}")
        out[f"{d}:{arm}"] = o
    r = welch(f1["code"], f1["text"])
    out[f"{d}:code-text"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
    ps.append(r[3])
print("\nPRIMARY: code - text, Welch two-sided, Holm over 3 datasets")
for d, pa in zip(TEST, holm(ps)):
    r = out[f"{d}:code-text"]
    r["holm"] = float(pa)
    print(f"  {d:7s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}  Holm {pa:.3g}")
json.dump(out, open("outputs/ct_scores.json", "w"), indent=1)
