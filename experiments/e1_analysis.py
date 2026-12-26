"""Study E1 (experiments/PREREG_e1_tuned_baseline_2026-12-26.md): the unaugmented model tuned on ACOS.
    python3 experiments/e1_analysis.py select   step 1: choice of learning rate and epochs per dataset by inner_dev quad F1 (no official test)
    python3 experiments/e1_analysis.py test     step 2: proposed minus tuned baseline on the test set, Welch, Holm over 2 datasets
Neither prints a score before all its runs are in and the audit is clean.
"""
import json
import os
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
B = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
NEW = os.environ.get("E1_NEW", "outputs")  # another folder only to test this script on made-up runs
CHOICE = f"{NEW}/e1_choice.json"
GRID = [("3e-5", 20), ("5e-5", 20), ("1e-4", 20), ("2e-4", 20), ("3e-4", 20), ("5e-5", 40), ("1e-4", 40)]
OUTWARD = {"3e-5": "2e-5", "3e-4": "5e-4"}
CURRENT = ("1e-4", 20)
FIXED = {"model_name": "google-t5/t5-base", "lang": "en", "max_steps": 0, "weight_decay": 0.0, "warmup_ratio": 0.0, "max_source_len": 256, "max_target_len": 384,
         "gen_max_len": 384, "num_beams": 1, "fp16": False, "aug_stage": "mixed", "views": 1, "order_mode": None, "limit": 0}
missing, bad, sha = [], [], {}


def read(run, seeds, d, train, test, files, order, batch, lr, epochs):
    """{seed: quad score} of one run folder; problems go to missing / bad."""
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(f"data/acos/{d}/{test}.jsonl")}
    res = {}
    for s in seeds:
        p = f"{run}/seed_{s}"
        try:
            rows, c = load_jsonl(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
        except FileNotFoundError:
            missing.append(p)
            continue
        a, why = c["args"], []
        if len(rows) != len(gold) or {r["id"] for r in rows} != set(gold) or any({tuple(q) for q in r["gold"]} != gold[r["id"]] for r in rows):
            why.append("scored reviews or gold quads differ")
        want = {"train_path": f"data/acos/{d}/{train}.jsonl", "dev_path": f"data/acos/{d}/dev.jsonl", "test_path": f"data/acos/{d}/{test}.jsonl", "aug_path": files,
                "tuple_order": order, "batch_size": batch[0], "grad_accum": batch[1], "lr": float(lr), "epochs": epochs, "patience": 10 if epochs == 40 else 5}
        why += [f"{k}={a.get(k)}" for k, v in want.items() if a.get(k) != v] + [f"{k}={a.get(k)}" for k, v in FIXED.items() if a.get(k, v) != v]
        if a.get("instruction", "none") != "none" or c["seed"] != s or "T4" not in c["gpu"] or c["versions"]["transformers"] != "4.57.6":
            why.append("instruction, seed, GPU or transformers version")
        why += [f"{f} has another content" for f, h in c["data_sha256"].items() if sha.setdefault(f, h) != h]
        if why:
            bad.append(f"{p}: {'; '.join(why)}")
        res[s] = score(rows)["quad"]
    return res


def audit():
    print(f"AUDIT: {len(missing)} runs missing, {len(bad)} with a problem")
    for p in missing[:12] + (["..."] if len(missing) > 12 else []):
        print("  missing", p)
    for b in bad:
        print("  bad", b)
    if missing or bad:
        print("No score is printed before every run is in and the audit is clean.")
        sys.exit(1)


def welch(x, y):
    vx, vy = S.variance(x) / len(x), S.variance(y) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.975, df) * (vx + vy) ** 0.5
    diff = S.mean(x) - S.mean(y)
    return diff, diff - h, diff + h, stats.ttest_ind(x, y, equal_var=False).pvalue


def inner(d, lr, ep):
    run = f"outputs/pa_{d}_none" if (lr, ep) == CURRENT else f"{NEW}/e1_{d}_lr{lr}_ep{ep}"
    return [v["f1"] for v in read(run, A, d, "inner_train", "inner_dev", [], "gold", (16, 1), lr, ep).values()]


def select():
    T = {d: {g: inner(d, *g) for g in GRID} for d in ("rest", "laptop")}
    audit()
    choice, more = {}, []
    for d, t in T.items():
        best = max(t, key=lambda g: S.mean(t[g]))
        if best[0] in OUTWARD:  # the edge of the grid: one more value, once
            g = (OUTWARD[best[0]], best[1])
            if os.path.isdir(f"{NEW}/e1_{d}_lr{g[0]}_ep{g[1]}"):
                t[g] = inner(d, *g)
                audit()
                best = max(t, key=lambda x: S.mean(t[x]))
            else:
                more.append(f"{d}: lr {g[0]}, {g[1]} epochs")
        print(f"\n{d}: inner_dev quad F1, 5 seeds")
        for g, x in t.items():
            print(f"  lr {g[0]:5s} epochs {g[1]}  {S.mean(x):6.2f} ± {S.stdev(x):.2f}{'  <- highest' if g == best else ''}{'  (current)' if g == CURRENT else ''}")
        choice[d] = {"lr": best[0], "epochs": best[1], "patience": 10 if best[1] == 40 else 5, "current": best == CURRENT,
                     "inner": {f"{g[0]}/{g[1]}": x for g, x in t.items()}}
    if more:
        print("\nAn edge of the grid was chosen. Run these before the choice is final:", more)
        sys.exit(1)
    json.dump(choice, open(CHOICE, "w"), indent=1)
    print(f"\nwrote {CHOICE}; the values go into the vars of round e1t in experiments/rounds.json")


def test():
    choice = json.load(open(CHOICE))
    seeds, V = A + B, {}
    for d in ("rest", "laptop"):
        c, vote, ada = choice[d], f"data/aug/cv_{d}_vote.jsonl", f"data/aug/acos_{d}_ada_joint.jsonl"
        V[d, "proposed"] = read(f"outputs/cv_{d}_v2", seeds, d, "train", "test", [vote, ada], "text", (8, 2), "1e-4", 20)
        V[d, "current"] = read(f"outputs/ac_{d}_none", seeds, d, "train", "test", [], "gold", (16, 1), "1e-4", 20)
        V[d, "copy"] = read(f"outputs/cp_{d}_copy", seeds, d, "train", "test", [f"data/aug/cp_{d}_copy.jsonl"], "text", (8, 2), "1e-4", 20)
        V[d, "tuned"] = V[d, "current"] if c["current"] else read(f"{NEW}/e1_{d}_tuned", seeds, d, "train", "test", [], "gold", (16, 1), c["lr"], c["epochs"])
    audit()
    f = lambda d, arm: [V[d, arm][s]["f1"] for s in seeds]  # noqa: E731
    out, ps = {"choice": choice}, []
    for d in ("rest", "laptop"):
        print(f"\n=== {d}: test quad F1, 18 seeds; tuned = lr {choice[d]['lr']}, {choice[d]['epochs']} epochs")
        for arm in ("current", "tuned", "copy", "proposed"):
            x = f(d, arm)
            print(f"  {arm:9s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(V[d, arm][s]['precision'] for s in seeds):.1f} R {S.mean(V[d, arm][s]['recall'] for s in seeds):.1f}")
            out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(seeds, x))}
        for x, y in (("proposed", "tuned"), ("tuned", "current"), ("copy", "tuned")):
            diff, lo, hi, p = welch(f(d, x), f(d, y))
            out[f"{d}:{x} - {y}"] = {"diff": diff, "ci": [lo, hi], "p": p}
            print(f"    {x} - {y}: {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        ps.append(out[f"{d}:proposed - tuned"]["p"])
    small, large = sorted(ps)
    adj = {small: min(1, 2 * small)}
    adj[large] = max(adj[small], large)
    print("\nPRIMARY: proposed minus tuned baseline, two-sided Welch, Holm over 2 datasets")
    for d, p in zip(("rest", "laptop"), ps):
        out[f"{d}:proposed - tuned"]["holm"] = adj[p]
        print(f"  {d:6s} {out[f'{d}:proposed - tuned']['diff']:+.2f}  p {p:.2e}  Holm {adj[p]:.2e}  -> {'difference' if adj[p] < 0.05 else 'no difference detected'}")
    json.dump(out, open(f"{NEW}/e1_quad_scores.json", "w"), indent=1)


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
