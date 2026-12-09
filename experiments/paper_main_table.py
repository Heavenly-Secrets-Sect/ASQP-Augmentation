"""Main table of the paper (Paraphrase, official test): every method on the same five seeds, recomputed from predictions.
Per dataset: proposed vs baseline and proposed vs MvP, two-sided Welch t-test on per-seed quad F1, Holm over the two
comparisons; 95 % Welch CI of the difference. Writes a JSON summary and, with --latex, the table body.
    python3 experiments/paper_main_table.py [--json out.json] [--latex out.tex]
"""
import argparse
import json
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import load_jsonl, score  # noqa: E402
from scipy import stats  # noqa: E402

A = [42, 123, 2024, 7, 99]
DATASETS = ["vi", "rest", "laptop"]
METHODS = [  # (label, run name per dataset)
    ("RC", {"vi": "cf_rc", "rest": "al_rest_rc", "laptop": "al_laptop_rc"}),
    ("GenDA", {"vi": "cf_genda", "rest": "al_rest_genda", "laptop": "al_laptop_genda"}),
    ("Baseline", {"vi": "cf_none", "rest": "ac_rest_none", "laptop": "ac_laptop_none"}),
    ("EDA", {"vi": "cf_eda", "rest": "al_rest_eda", "laptop": "al_laptop_eda"}),
    ("Concat", {"vi": "cf_concat", "rest": "al_rest_concat", "laptop": "al_laptop_concat"}),
    ("ADA", {"vi": "cf_ada_joint", "rest": "al_rest_ada_joint", "laptop": "al_laptop_ada_joint"}),
    ("MvP", {"vi": "cf_mvp", "rest": "al_rest_mvp", "laptop": "al_laptop_mvp"}),
    ("Proposed", {d: f"cv_{d}_v2" for d in DATASETS}),
]


def f1s(run):
    out = []
    for s in A:
        rows = load_jsonl(f"outputs/{run}/seed_{s}/test_predictions.jsonl")
        out.append(score([{"gold": [tuple(q) for q in r["gold"]], "pred": [tuple(q) for q in r["pred"]], "n_invalid": 0}
                          for r in rows])["quad"])
    return out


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


ap = argparse.ArgumentParser()
ap.add_argument("--json")
ap.add_argument("--latex")
a = ap.parse_args()
R = {m: {d: f1s(runs[d]) for d in DATASETS} for m, runs in METHODS}
F = {m: {d: [q["f1"] for q in R[m][d]] for d in DATASETS} for m in R}
out = {"table": {}, "tests": {}}
for m in F:
    out["table"][m] = {d: {"mean": S.mean(F[m][d]), "sd": S.stdev(F[m][d]),
                           "P": S.mean(q["precision"] for q in R[m][d]), "R": S.mean(q["recall"] for q in R[m][d])}
                       for d in DATASETS}
    out["table"][m]["avg"] = S.mean(out["table"][m][d]["mean"] for d in DATASETS)
print(f"{'method':10s}" + "".join(f"{d:>16s}" for d in DATASETS) + f"{'avg':>8s}")
for m in F:
    print(f"{m:10s}" + "".join(f"{out['table'][m][d]['mean']:9.2f} ± {out['table'][m][d]['sd']:.2f}" for d in DATASETS)
          + f"{out['table'][m]['avg']:8.2f}")
for d in DATASETS:
    res = [welch(F["Proposed"][d], F[b][d]) for b in ("Baseline", "MvP")]
    for b, r, pa in zip(("Baseline", "MvP"), res, holm([r[3] for r in res])):
        out["tests"][f"{d}:{b}"] = {"diff": r[0], "ci": [r[1], r[2]], "p": r[3], "holm": pa}
        print(f"{d:6s} proposed - {b:8s} {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] p {r[3]:.2e} Holm {pa:.2e}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
if a.latex:
    best = {d: sorted(F, key=lambda m: -out["table"][m][d]["mean"])[:2] for d in DATASETS}
    best["avg"] = sorted(F, key=lambda m: -out["table"][m]["avg"])[:2]
    def cell(m, d):
        v = out["table"][m]["avg"] if d == "avg" else out["table"][m][d]["mean"]
        s = f"{v:.2f}" if d == "avg" else f"{v:.2f} $\\pm$ {out['table'][m][d]['sd']:.2f}"
        return f"\\textbf{{{s}}}" if m == best[d][0] else (f"\\underline{{{s}}}" if m == best[d][1] else s)
    with open(a.latex, "w") as f:
        for m in F:
            f.write(f"{m} & " + " & ".join(cell(m, d) for d in DATASETS + ["avg"]) + " \\\\\n")
