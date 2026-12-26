"""Arm ft: does vLLM sample the same labels as HF generate from one and the same adapter? (llm/ft_views.py, --backend hf vs vllm)

    python scripts/compare_ft.py --dataset rest --in data/aug/acos_rest_pool_train.jsonl --a outputs/ft_check/rest_hf --b outputs/ls_views/rest_ft

Same yardstick and rule as scripts/compare_views.py, per review instead of per call of 10 reviews: the samples of every prompt are split in two halves ({0,1}, {2,3}: 10 views
per review, a quad needs 6); delta = F1 between halves of a and b, minus the mean F1 between the halves inside a and inside b; 95 % interval by bootstrap over reviews.
Rule, fixed before any vLLM run of this arm: equivalent when the whole interval lies above -0.03 and the quads per answer differ by less than 5 %. Only pool texts are read.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "llm"), str(ROOT / "src")]
import inlg as I  # noqa: E402
from asqp_common import load_jsonl  # noqa: E402
from aug.st_scorer import found  # noqa: E402
from vllm_sampler import read_cache  # noqa: E402

HALVES = ((0, 1), (2, 3))


def f1(t):
    return 2 * sum(x[0] for x in t) / max(1, sum(x[1] + x[2] for x in t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(I.DATASETS))
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--a", required=True, help="path without suffix: <a>.report.json and <a>.views_cache.jsonl")
    ap.add_argument("--b", required=True)
    ap.add_argument("--min", type=int, default=400, help="fewest reviews that both caches must share")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    I.use_profile(json.load(open(a.a + ".report.json")).get("profile", "qwen"))
    labels, items, sides = I.Labels(a.dataset), load_jsonl(ROOT / a.inp), {}
    for n, pre in (("a", a.a), ("b", a.b)):
        r = json.load(open(pre + ".report.json"))
        tag = f"vllm|{r['max_new']}|" if r.get("backend") == "vllm" else ""
        sides[n] = (read_cache(pre + ".views_cache.jsonl"), f"{tag}{r['adapter']}|{r['temp']}|1.0|{r['samples']}|42|")
    rows, st = [], {n: collections.Counter() for n in "ab"}
    for x in items:
        keys = {n: [hashlib.sha256((pre + I.prompt(a.dataset, x["text"], o)).encode()).hexdigest() for o in I.EL_ORDERS] for n, (_, pre) in sides.items()}
        if not all(k in sides[n][0] for n in keys for k in keys[n]):
            continue
        kept = {}
        for n in keys:
            votes = {h: collections.Counter() for h in (*HALVES, None)}
            for k in keys[n]:
                for si, g in enumerate(sides[n][0][k]):
                    q = set(labels.parse(g)[0])
                    st[n]["answers"] += 1
                    st[n]["quads"] += len(q)
                    for h in votes:
                        if h is None or si in h:
                            votes[h].update(q)
            for h, v in votes.items():
                kept[n, h] = {q for q, c in v.items() if c >= (13 if h is None else 6) and found(q[1], x["text"]) and found(q[2], x["text"])}
        t = lambda p, q: (len(kept[p] & kept[q]), len(kept[p]), len(kept[q]))  # noqa: E731
        h1, h2 = HALVES
        rows.append((t(("a", h1), ("a", h2)), t(("b", h1), ("b", h2)), t(("a", h1), ("b", h2)), t(("a", h2), ("b", h1)), t(("a", None), ("b", None))))
    if len(rows) < a.min:
        raise SystemExit(f"only {len(rows)} reviews are in both caches (same adapter path, input and settings?)")

    def delta(s):
        return f1([r[2] for r in s] + [r[3] for r in s]) - (f1([r[0] for r in s]) + f1([r[1] for r in s])) / 2
    rng = random.Random(0)
    boot = sorted(delta(rng.choices(rows, k=len(rows))) for _ in range(a.boot))
    lo, hi = boot[int(0.025 * a.boot)], boot[int(0.975 * a.boot) - 1]
    qpa = {n: st[n]["quads"] / st[n]["answers"] for n in "ab"}
    rel = qpa["b"] / qpa["a"] - 1
    ok = lo > -0.03 and abs(rel) < 0.05
    print(f"{len(rows)} reviews in both caches; quads per answer a {qpa['a']:.3f}, b {qpa['b']:.3f} ({rel:+.1%})")
    print(f"F1 between 10-view halves: inside a {f1([r[0] for r in rows]):.3f}, inside b {f1([r[1] for r in rows]):.3f}, across {f1([r[2] for r in rows] + [r[3] for r in rows]):.3f}; 25-view labels a vs b {f1([r[4] for r in rows]):.3f}")
    print(f"delta {delta(rows):+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'EQUIVALENT' if ok else 'NOT shown equivalent'} (rule: interval above -0.03, quads within 5 %)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
