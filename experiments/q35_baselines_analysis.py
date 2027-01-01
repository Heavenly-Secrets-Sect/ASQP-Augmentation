"""Qwen3.5-9B on the sets of EDA, GenDA and ADA (registered in experiments/PREREG_qwen35_baselines_2027-01-01.md): runs outputs/llm35/<d>_<arm>/seed_<s>.
PRIMARY per dataset: mvpt - eda, mvpt - genda, mvpt - ada, two-sided Welch on per-seed test quad F1, Holm over the 3 methods within the dataset.
Without correction: each of the three minus none (gold) and minus copy.
The test set is read ONCE, when all 45 new runs are in and the audit is clean (--allow-partial: audit only, prints no score).
    python3 experiments/q35_baselines_analysis.py [--allow-partial]
"""
import hashlib
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
partial = "--allow-partial" in sys.argv[1:]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
NEW, OLD = ["eda", "genda", "ada"], ["none", "copy", "mvpt"]
FILE = {"eda": "eda", "genda": "genda", "ada": "ada_joint"}
STEPS = {"vi": {"eda": 1335, "genda": 1335, "ada": 1805}, "rest": {"eda": 960, "genda": 960, "ada": 1310}, "laptop": {"eda": 1835, "genda": 1835, "ada": 3795}}  # of the plan
SAME = ("model", "backend", "profile", "rank", "lora_alpha", "lr", "batch", "weight_decay", "warmup_steps", "neftune", "max_grad_norm", "tuple_order", "test_beams", "test_batch", "max_steps", "limit_test")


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


sha = {}


def digest(p):
    if p not in sha:
        sha[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return sha[p]


M, bad, missing, gpus = {}, [], [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm in OLD + NEW:
        for s in A:
            p = f"outputs/llm35/{d}_{arm}/seed_{s}"
            try:
                rows, cfg, met = load_jsonl(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json")), json.load(open(f"{p}/metrics.json"))
            except FileNotFoundError:
                missing.append(p)
                continue
            a, why = cfg["args"], []
            M[(d, arm, s)] = score(rows)
            if len(rows) != len(gold) or {r["id"] for r in rows} != set(gold) or any({tuple(q) for q in r["gold"]} != gold[r["id"]] for r in rows):
                why.append("test rows")
            if abs(met["test"]["quad"]["f1"] - M[(d, arm, s)]["quad"]["f1"]) > 1e-6:
                why.append("stored score differs from the recomputed one")
            if a["seed"] != s or a["dataset"] != d:
                why.append("seed or dataset")
            if arm in NEW:
                want = f"data/aug/{FILE[arm]}.jsonl" if d == "vi" else f"data/aug/acos_{d}_{FILE[arm]}.jsonl"
                ref = json.load(open(f"outputs/llm35/{d}_none/seed_{s}/run_config.json"))
                why += [f"{k}: {a.get(k)} / {ref['args'].get(k)}" for k in SAME if k != "model" and a.get(k) != ref["args"].get(k)]
                why += [f"version {k}" for k in ref["versions"] if k in ("torch", "transformers", "unsloth", "peft", "bitsandbytes") and cfg["versions"].get(k) != ref["versions"][k]]
                if list(a.get("aug_path") or []) != [want] or a["epochs"] != 5:
                    why.append("training data or epochs")
                if any(digest(f) != h for f, h in cfg["data_sha256"].items()):
                    why.append("sha256 of the training files")
                if abs(cfg["optimizer_steps"] - STEPS[d][arm]) > 5:
                    why.append(f"steps {cfg['optimizer_steps']}, planned {STEPS[d][arm]}")
                if cfg["truncated"]:
                    why.append(f"truncated {cfg['truncated']}")
                gpus[cfg.get("gpu", "?")] = gpus.get(cfg.get("gpu", "?"), 0) + 1
            if why:
                bad.append(f"{p}: {why}")
print("AUDIT:", "clean" if not bad else "\n  ".join(["NOT clean"] + bad), f"({len(M)} of 90 runs) | GPUs of the new runs:", gpus)
print("missing runs:", len(missing), missing)
if partial:
    sys.exit(0)
if bad or missing:
    sys.exit("No test is computed before all runs are in and the audit is clean.")

out = {}
for d in TEST:
    f = lambda arm, k="f1": [M[(d, arm, s)]["quad"][k] for s in A]  # noqa: E731
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R")
    for arm in OLD + NEW:
        x = f(arm)
        print(f"{arm:6s} {S.mean(x):6.2f} ± {S.stdev(x):.2f} | P {S.mean(f(arm, 'precision')):.2f} ± {S.stdev(f(arm, 'precision')):.2f}  R {S.mean(f(arm, 'recall')):.2f} ± {S.stdev(f(arm, 'recall')):.2f}")
        out[f"{d}:{arm}"] = {"mean": S.mean(x), "sd": S.stdev(x), "seeds": dict(zip(A, x))}
    R = [welch(f("mvpt"), f(k)) for k in NEW]
    print("PRIMARY, Holm over 3 methods")
    for k, r, h in zip(NEW, R, holm([r[3] for r in R])):
        print(f"  mvpt - {k:6s} {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]  p {r[3]:.3g}  Holm {h:.3g}")
        out[f"{d}:mvpt-{k}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3], "holm": h}
    print("without correction")
    for k in NEW:
        for b in ("none", "copy"):
            r = welch(f(k), f(b))
            print(f"  {k:6s} - {b:5s} {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]  p {r[3]:.3g}")
            out[f"{d}:{k}-{b}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
json.dump(out, open("outputs/q35_baselines_scores.json", "w"), indent=1)
