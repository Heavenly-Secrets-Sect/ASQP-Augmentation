"""Do two answer caches of the 25-view labeller come from the same labeller? (HF generate vs vLLM, before a pool is labelled with the new backend.)

    python scripts/compare_views.py --dataset vi --in data/aug/st_pool_train.jsonl --a outputs/ls_views/vi_q32v.s1of10 --b outputs/vllm_pilot/vi_q32v --cut_b 700 --tok <Qwen folder>

Sampling is random, so single answers never match. The yardstick is the labeller's own noise: the samples of every prompt are split in two halves ({0,1} and {2,3}:
10 views per review, a quad needs 6), each half is voted on its own, and the F1 between two halves is measured inside a, inside b and across a and b.
If the backends are equivalent, the agreement across is as high as the agreement inside. Reported: delta = across - mean(inside a, inside b), 95 % interval by
bootstrap over the 10-review calls. Rule, fixed before any vLLM run: equivalent when the whole interval lies above -0.03, and the numbers of quads per
view differ by less than 5 %.
--cut_b N shortens the answers of b to N tokens (the HF shards of Vi were made with a cap of 700, the vLLM runs use 1024). Only pool (train-side) texts are read.
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import llm_views as V  # noqa: E402
from asqp_common import load_jsonl  # noqa: E402
from aug.st_scorer import found  # noqa: E402
from vllm_sampler import read_cache  # noqa: E402

HALVES = ((0, 1), (2, 3))


def views(prefix, prompts):
    """{prompt: answers} of the prompts present in the cache <prefix>.views_cache.jsonl, with the key settings of its report."""
    r = json.load(open(prefix + ".report.json"))
    tag = f"vllm|{r['max_new']}|" if r.get("backend") == "vllm" else ""
    cache = read_cache(prefix + ".views_cache.jsonl")
    got = {}
    for p in prompts:
        k = hashlib.sha256(f"{tag}{r['model']}|{r['temp']}|{r.get('top_p', 1.0)}|{r['samples']}|{r.get('sample_seed', 42)}|{p}".encode()).hexdigest()
        if k in cache:
            got[p] = cache[k]
    return got


def f1(pairs):
    tp, na, nb = (sum(x) for x in zip(*pairs))
    return 2 * tp / max(1, na + nb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(V.DATA))
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--a", required=True, help="path without suffix: <a>.report.json and <a>.views_cache.jsonl")
    ap.add_argument("--b", required=True)
    ap.add_argument("--cut_b", type=int, default=0)
    ap.add_argument("--tok", default="")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    d, cats = a.dataset, V.inventory(a.dataset)
    train = load_jsonl(ROOT / V.DATA[d] / "train.jsonl")
    items = load_jsonl(ROOT / a.inp)
    shots = [V.shots_block(train, 10, 42, V.ORDERS[o]) for o in range(5)]
    chunks = [items[i:i + 10] for i in range(0, len(items), 10)]
    prompts = {(ci, o): V.build_prompt(d, cats, shots, c, o) for ci, c in enumerate(chunks) for o in range(5)}
    A, B = views(a.a, prompts.values()), views(a.b, prompts.values())
    use = [ci for ci in range(len(chunks)) if all(prompts[ci, o] in A and prompts[ci, o] in B for o in range(5))]
    if not use:
        raise SystemExit("no call of 10 reviews is in both caches (same input file, --per_call, shots and settings?)")
    if a.cut_b:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tok)
        cut = lambda s: tok.decode(tok(s, add_special_tokens=False)["input_ids"][:a.cut_b], skip_special_tokens=True)  # noqa: E731
        B = {p: [cut(s) for s in B[p]] for ci in use for p in (prompts[ci, o] for o in range(5))}
    cs = set(cats)
    stats = {n: collections.Counter() for n in "ab"}
    kept = {}  # (side, half, call) -> set of (review, quad); half None = all 25 views
    for ci in use:
        for side, S in (("a", A), ("b", B)):
            votes = {h: collections.Counter() for h in (*HALVES, None)}
            for o in range(5):
                for si, s in enumerate(S[prompts[ci, o]]):
                    stats[side]["answers"] += 1
                    stats[side]["no_json"] += not V.is_json(s)
                    qs = {(j, q) for j, l in V.parse(s, len(chunks[ci]), cs, V.ORDERS[o]).items() for q in l}
                    stats[side]["quads"] += len(qs)
                    for h in votes:
                        if h is None or si in h:
                            votes[h].update(qs)
            for h, v in votes.items():
                need = 13 if h is None else 6
                kept[side, h, ci] = {(j, q) for (j, q), c in v.items() if c >= need and all(found(q[e], chunks[ci][j - 1]["text"]) for e in (1, 2))}
    comps = {"inside a": [("a", 0, "a", 1)], "inside b": [("b", 0, "b", 1)], "across": [("a", 0, "b", 1), ("a", 1, "b", 0)]}
    cnt = {n: {ci: [(len(x & y), len(x), len(y)) for s1, h1, s2, h2 in l for x, y in [(kept[s1, HALVES[h1], ci], kept[s2, HALVES[h2], ci])]] for ci in use} for n, l in comps.items()}

    def measure(sample):
        v = {n: f1([t for ci in sample for t in c[ci]]) for n, c in cnt.items()}
        return v, v["across"] - (v["inside a"] + v["inside b"]) / 2
    v, delta = measure(use)
    rng = random.Random(0)
    boot = sorted(measure(rng.choices(use, k=len(use)))[1] for _ in range(a.boot))
    lo, hi = boot[int(0.025 * a.boot)], boot[int(0.975 * a.boot) - 1]
    print(f"{len(use)} calls = {sum(len(chunks[ci]) for ci in use)} reviews in both caches")
    qpv = {}
    for side in "ab":
        s = stats[side]
        full = [kept[side, None, ci] for ci in use]
        qpv[side] = s["quads"] / s["answers"]
        print(f"  {side}: answers without JSON {s['no_json'] / s['answers']:.1%}; quads per answer {qpv[side]:.2f}; 25 views keep {sum(map(len, full))} quads in {sum(len({j for j, _ in x}) for x in full)} reviews")
    full = [(len(kept["a", None, ci] & kept["b", None, ci]), len(kept["a", None, ci]), len(kept["b", None, ci])) for ci in use]
    print("  F1 between 10-view halves: " + ", ".join(f"{n} {x:.3f}" for n, x in v.items()) + f"; F1 of the 25-view labels a vs b {f1(full):.3f}")
    rel = qpv["b"] / qpv["a"] - 1
    ok = lo > -0.03 and abs(rel) < 0.05
    print(f"  delta {delta:+.3f} [{lo:+.3f}, {hi:+.3f}], quads per answer {rel:+.1%} -> {'EQUIVALENT' if ok else 'NOT shown equivalent'} (rule: interval above -0.03, quads within 5 %)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
