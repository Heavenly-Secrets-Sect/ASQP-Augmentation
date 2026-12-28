"""Second and third writer of the pool (pre-registered, experiments/PREREG_qr_second_generator_2026-12-27.md with its amendment): gr = GPT-6 Luna, qr = Qwen4-35B-A3B.
Arm <g>_<d> = gold + voted pool of the new writer + ADA joint, configuration of cv_<d>_v2, seeds 42 123 2024 7 99.
PRIMARY: each arm - unaugmented model (10 seeds), two-sided Welch on per-seed test quad F1, Holm over 2 writers x 3 datasets.
SECONDARY (uncorrected): arm - the GPT-4.1-mini pool (cv_<d>_v2, 5 seeds); on ACOS arm - the tuned unaugmented model of E1 (18 seeds).
The test scores of both arms are read ONCE, when all 30 runs are in (--allow-partial: audit only, nothing is scored). Written before any of the 30 students was trained.
The 30 students run on an RTX PRO 6000 (Modal), not on the T4 of the reference arms: changed on 2026-12-28 before any student had finished.
    python3 experiments/qr_analysis.py [--allow-partial]
"""
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, quad_tuple, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
A10 = A + [11, 13, 17, 19, 23]
A18 = A10 + [29, 31, 37, 41, 43, 47, 53, 59]
TEST = {"vi": "data/restaurant_v1/test.jsonl", "rest": "data/acos/rest/test.jsonl", "laptop": "data/acos/laptop/test.jsonl"}
BASE = {"vi": "cf_none", "rest": "ac_rest_none", "laptop": "ac_laptop_none"}
NEW = ["gr", "qr"]


def arms(d):
    r = {"base": (BASE[d], A10), "gpt41": (f"cv_{d}_v2", A), **{g: (f"{g}_{d}", A) for g in NEW}}
    return r if d == "vi" else {**r, "tuned": (f"e1_{d}_tuned", A18)}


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
    h, d = stats.t.ppf(0.975, df) * (vx + vy) ** 0.5, S.mean(x) - S.mean(y)
    return d, d - h, d + h, stats.ttest_ind(x, y, equal_var=False).pvalue


runs, bad, missing, gpus = {}, [], [], {}
for d in TEST:
    gold = {x["id"]: {quad_tuple(q) for q in x["quads"]} for x in load_jsonl(TEST[d])}
    for arm, (run, seeds) in arms(d).items():
        for s in seeds:
            p = f"outputs/{run}/seed_{s}"
            try:
                rows, cfg = load_jsonl(f"{p}/test_predictions.jsonl"), json.load(open(f"{p}/run_config.json"))
            except FileNotFoundError:
                missing.append(p)
                continue
            a = cfg["args"]
            ok = (len(rows) == len(gold) and {r["id"] for r in rows} == set(gold) and all({tuple(q) for q in r["gold"]} == gold[r["id"]] for r in rows)
                  and a["test_path"] == TEST[d])
            if arm in NEW:  # the configuration of cv_<d>_v2 with the pool of the new writer
                ok &= (a["aug_path"] == [f"data/aug/{arm}_{d}_vote.jsonl", ada(d)] and a.get("tuple_order") == "text" and int(a["batch_size"]) == 8
                       and int(a["grad_accum"]) == 2 and float(a["lr"]) == 1e-4 and "RTX PRO 6000" in (cfg.get("gpu") or ""))
            if d != "vi":
                ok &= a.get("lang") == "en" and a["model_name"] == "google-t5/t5-base"
            if not ok:
                bad.append(p)
            gpus[f"{arm}: {cfg.get('gpu', '?')}"] = gpus.get(f"{arm}: {cfg.get('gpu', '?')}", 0) + 1
            runs[(d, arm, s)] = rows
print("AUDIT:", "clean" if not bad else ["bad"] + bad, f"({len(runs)} runs) | GPUs:", gpus)
print("missing runs:", len(missing), missing[:30])
if bad:
    sys.exit(1)
if "--allow-partial" in sys.argv:
    sys.exit(0)
if missing:
    print("Not every planned run is in: nothing is scored. Use --allow-partial for an audit only.")
    sys.exit(2)

out, keys, ps = {}, [], []
for d in TEST:
    print(f"\n=== {d}: test quad F1 mean ± sd | P / R | seeds")
    f1 = {}
    for arm, (_, seeds) in arms(d).items():
        sc = [score(runs[(d, arm, s)])["quad"] for s in seeds]
        f1[arm] = [x["f1"] for x in sc]
        out[f"{d}:{arm}"] = {"mean": S.mean(f1[arm]), "sd": S.stdev(f1[arm]), "seeds": dict(zip(seeds, f1[arm]))}
        print(f"{arm:6s} {S.mean(f1[arm]):6.2f} ± {S.stdev(f1[arm]):.2f} | {S.mean(x['precision'] for x in sc):.1f} / {S.mean(x['recall'] for x in sc):.1f} | {len(seeds)}")
    for g in NEW:
        for ref in [r for r in ("base", "gpt41", "tuned") if r in f1]:
            r = welch(f1[g], f1[ref])
            out[f"{d}:{g}-{ref}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3]}
        keys.append(f"{d}:{g}-base")
        ps.append(out[keys[-1]]["p"])
print("\nPRIMARY: new pool - unaugmented (10 seeds), Welch two-sided, Holm over", len(ps), "comparisons")
for k, pa in zip(keys, holm(ps)):
    r = out[k]
    r["holm"] = float(pa)
    print(f"  {k:16s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}  Holm {pa:.3g}")
print("secondary, uncorrected")
for k, r in out.items():
    if k.endswith(("-gpt41", "-tuned")):
        print(f"  {k:16s} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  p {r['p']:.3g}")
json.dump(out, open("outputs/qr_scores.json", "w"), indent=1)
