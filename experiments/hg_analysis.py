"""Homogenization analysis (EXPLORATORY, post hoc, 2026-12-07; knowledge-base note asqp-gia-thuyet-homogenization).
CPU only; uses train, the GPT pools and their labels. HG4 reads existing test predictions for reporting only.

HG1  text: GPT-filled spans vs the gold spans they replaced (token diff of each pool text against its source review,
     meta.source), length-matched; plus whole texts before the filters (LLM cache) / after (pool) / gold train.
HG2  the same fill / gold ratios per dataset (Vi vs Rest = same domain, other language).
HG3  labels: gold train vs one MvP teacher (majority of its 5 views) vs the 25-view vote of the method.
HG4  P / R and F1 by implicit type on test: baseline, MvP, Copy, proposed.
HG5  marginal novelty of the vote file along the nested order of round am (10 ... 100 %).
Every diversity number is computed on samples of equal size (mean over 20 draws), since raw type counts grow with size.
    python3 experiments/hg_analysis.py
"""
import collections
import difflib
import json
import math
import random
import re
import statistics as S
import sys

sys.path.insert(0, "src")
from asqp_common import NULL, load_jsonl, score  # noqa: E402
from aug.gold_subsets import order as nested_order  # noqa: E402
from aug.mvd import votes  # noqa: E402
from aug.st_scorer import as_quads, found  # noqa: E402

D = {"vi": {"train": "data/restaurant_v1/train.jsonl", "pool": "data/aug/st_pool_train.jsonl",
            "cache": "data/aug/syn_infill.llm_cache.jsonl", "test": "data/restaurant_v1/test.jsonl",
            "runs": {"baseline": "cf_none", "MvP": "cf_mvp", "Copy": "cp_vi_copy", "proposed": "cv_vi_v2"}},
     **{d: {"train": f"data/acos/{d}/train.jsonl", "pool": f"data/aug/acos_{d}_pool_train.jsonl",
            "cache": f"data/aug/acos_{d}_infill.llm_cache.jsonl", "test": f"data/acos/{d}/test.jsonl",
            "runs": {"baseline": f"ac_{d}_none", "MvP": f"al_{d}_mvp", "Copy": f"cp_{d}_copy", "proposed": f"cv_{d}_v2"}}
        for d in ("rest", "laptop")}}
A = [42, 123, 2024, 7, 99]
ALL = A + [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
DRAWS = 20


def ngrams(toks, n):
    return list(zip(*[toks[i:] for i in range(n)]))


def diversity(seqs, n_sample, rng):
    """Mean over draws of equal-size samples: distinct-1/2 (types / tokens), unigram entropy, mean pairwise Jaccard of
    token sets (500 pairs), mean length."""
    out = collections.defaultdict(list)
    for _ in range(DRAWS):
        s = rng.sample(seqs, n_sample)
        toks = [t for x in s for t in x]
        bi = [g for x in s for g in ngrams(x, 2)]
        c = collections.Counter(toks)
        out["distinct1"].append(len(c) / max(1, len(toks)))
        out["distinct2"].append(len(set(bi)) / max(1, len(bi)))
        out["entropy1"].append(-sum(v / len(toks) * math.log2(v / len(toks)) for v in c.values()))
        js = []
        for _ in range(500):
            a, b = rng.sample(s, 2)
            a, b = set(a), set(b)
            js.append(len(a & b) / max(1, len(a | b)))
        out["jaccard"].append(S.mean(js))
        out["length"].append(S.mean(len(x) for x in s))
    return {k: round(S.mean(v), 4) for k, v in out.items()}


def span_pairs(pool, train):
    """(filled tokens, replaced gold tokens) for every changed region of a pool text against its source review."""
    src = {x["id"]: x["text"].split() for x in train}
    fills, golds = [], []
    for x in pool:
        s = src.get(x.get("meta", {}).get("source"))
        if not s:
            continue
        t = x["text"].split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=s, b=t, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            if j2 > j1:
                fills.append(t[j1:j2])
            if i2 > i1:
                golds.append(s[i1:i2])
    return fills, golds


def length_matched(a, b, rng):
    """Equal numbers of sequences of each length from a and b (lengths 1 ... 30)."""
    ba, bb = collections.defaultdict(list), collections.defaultdict(list)
    for x in a:
        ba[len(x)].append(x)
    for x in b:
        bb[len(x)].append(x)
    oa, ob = [], []
    for n in range(1, 31):
        k = min(len(ba[n]), len(bb[n]))
        oa += rng.sample(ba[n], k)
        ob += rng.sample(bb[n], k)
    return oa, ob


def cache_texts(path):
    out = []
    for r in load_jsonl(path):
        for line in (r.get("output") or "").splitlines():
            line = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
            if line:
                out.append(line.lower().split())
    return out


def teacher_labels(path):
    """One teacher: quads predicted by a majority of its own views and grounded in the text (as mvd.py select)."""
    out = []
    for r in load_jsonl(path):
        c = votes(r)
        k = len(r["generations"]) // 2 + 1
        quads = [q for q, n in c.items() if n >= k and found(q[1], r["text"]) and found(q[2], r["text"])]
        if quads:
            out.append({"text": r["text"], "quads": as_quads(quads)})
    return out


def imp_type(q):
    return ("E" if q["aspect"] != NULL else "I") + "A-" + ("E" if q["opinion"] != NULL else "I") + "O"


def label_stats(rows, n_quads, rng):
    qs = [q for x in rows for q in x["quads"]]
    types = collections.Counter(imp_type(q) for q in qs)
    pol = collections.Counter(q["polarity"] for q in qs)
    ent, opt, cats = [], [], []
    for _ in range(DRAWS):
        s = rng.sample(qs, n_quads)
        c = collections.Counter(q["category"] for q in s)
        ent.append(-sum(v / n_quads * math.log2(v / n_quads) for v in c.values()))
        opt.append(len({q["opinion"].lower() for q in s if q["opinion"] != NULL}))
        cats.append(len(c))
    return {"quads": len(qs), "implicit_pct": round(100 * (len(qs) - types["EA-EO"]) / len(qs), 1),
            "types_pct": {t: round(100 * types[t] / len(qs), 1) for t in ("EA-EO", "EA-IO", "IA-EO", "IA-IO")},
            "neutral_pct": round(100 * pol["neutral"] / len(qs), 1),
            f"category_entropy@{n_quads}": round(S.mean(ent), 3), f"opinion_types@{n_quads}": round(S.mean(opt), 1),
            f"categories@{n_quads}": round(S.mean(cats), 1)}


rng = random.Random(13)
R = {}
for d, c in D.items():
    print(f"\n######## {d}")
    train, pool = load_jsonl(c["train"]), load_jsonl(c["pool"])
    r = R[d] = {}

    # HG1 / HG2: filled spans vs the gold spans they replaced
    fills, golds = span_pairs(pool, train)
    f_m, g_m = length_matched(fills, golds, rng)
    n = min(2000, len(f_m))
    r["spans"] = {"pairs_fill": len(fills), "pairs_gold": len(golds), "length_fill": round(S.mean(map(len, fills)), 2),
                  "length_gold": round(S.mean(map(len, golds)), 2), "length_matched_n": len(f_m),
                  "fill": diversity(f_m, n, rng), "gold": diversity(g_m, n, rng)}
    r["spans"]["ratio_fill_over_gold"] = {k: round(r["spans"]["fill"][k] / r["spans"]["gold"][k], 3)
                                          for k in ("distinct1", "distinct2", "entropy1", "jaccard")}
    print(f"HG1 spans: {len(fills)} filled / {len(golds)} replaced (mean length {r['spans']['length_fill']} vs "
          f"{r['spans']['length_gold']}); length-matched n = {len(f_m)}, samples of {n}")
    for k in ("distinct1", "distinct2", "entropy1", "jaccard"):
        print(f"   {k:9s} fill {r['spans']['fill'][k]:.4f}  gold {r['spans']['gold'][k]:.4f}  "
              f"ratio {r['spans']['ratio_fill_over_gold'][k]:.3f}")

    # whole texts: before filters (cache) / after (pool) / gold train
    texts = {"gold train": [x["text"].split() for x in train], "LLM output (before filters)": cache_texts(c["cache"]),
             "pool (after filters)": [x["text"].split() for x in pool]}
    n = min(len(v) for v in texts.values())
    r["texts"] = {}
    for k, v in texts.items():
        dup = 100 * (1 - len({" ".join(x) for x in v}) / len(v))
        lens = sorted(map(len, v))
        r["texts"][k] = {"n": len(v), "duplicate_pct": round(dup, 2), "p90_length": lens[int(0.9 * len(lens))],
                         **diversity(v, n, rng)}
        t = r["texts"][k]
        print(f"   text {k:28s} n {len(v):6d} dup {t['duplicate_pct']:5.2f}%  len {t['length']:.1f} (p90 {t['p90_length']})"
              f"  distinct2@{n} {t['distinct2']:.4f}  jaccard {t['jaccard']:.4f}")

    # HG3: labels
    vote = load_jsonl(f"data/aug/cv_{d}_vote.jsonl")
    one = teacher_labels(f"data/aug/cv_mvpt/{d}_s42.jsonl")
    nq = min(sum(len(x["quads"]) for x in rows) for rows in (train, one, vote))
    r["labels"] = {"gold train": label_stats(train, nq, rng), "one teacher (s42, 5 views)": label_stats(one, nq, rng),
                   "vote (25 views)": label_stats(vote, nq, rng)}
    print(f"HG3 labels (diversity on {nq} quads):")
    for k, v in r["labels"].items():
        print(f"   {k:28s} implicit {v['implicit_pct']:5.1f}%  neutral {v['neutral_pct']:4.1f}%  cat-entropy "
              f"{v[f'category_entropy@{nq}']:.3f}  categories {v[f'categories@{nq}']:5.1f}  opinion types {v[f'opinion_types@{nq}']:6.1f}")

    # HG5: marginal novelty along the nested order of round am
    ordr = nested_order(vote, 13)
    seen_op, seen_cp, seen_bi, prev, rows = set(), set(), set(), 0, []
    for pc in (10, 20, 30, 50, 80, 100):
        k = math.ceil(pc / 100 * len(vote))
        add = [vote[i] for i in ordr[prev:k]]
        qs = [q for x in add for q in x["quads"]]
        toks = sum(len(x["text"].split()) for x in add)
        new_op = {q["opinion"].lower() for q in qs if q["opinion"] != NULL} - seen_op
        new_cp = {(q["category"], q["polarity"]) for q in qs} - seen_cp
        new_bi = {g for x in add for g in ngrams(x["text"].split(), 2)} - seen_bi
        rows.append({"p": pc, "added_texts": len(add), "new_opinions_per_1k_quads": round(1000 * len(new_op) / max(1, len(qs)), 1),
                     "new_cat_pol": len(new_cp), "new_bigrams_per_1k_tokens": round(1000 * len(new_bi) / max(1, toks), 1)})
        seen_op |= new_op
        seen_cp |= new_cp
        seen_bi |= new_bi
        prev = k
    r["novelty"] = rows
    print("HG5 novelty per increment: " + "; ".join(f"{x['p']}%: op {x['new_opinions_per_1k_quads']}/1k q, "
                                                     f"bigram {x['new_bigrams_per_1k_tokens']}/1k tok" for x in rows))

    # HG4: P / R and F1 by implicit type on test (reporting only)
    r["test"] = {}
    print("HG4 test (mean over seeds): P / R / F1, then F1 by type EA-EO EA-IO IA-EO IA-IO")
    for arm, run in c["runs"].items():
        seeds = [s for s in (A if d == "vi" else ALL)
                 if __import__("os").path.exists(f"outputs/{run}/seed_{s}/test_predictions.jsonl")]
        ms = [score([{"gold": [tuple(q) for q in x["gold"]], "pred": [tuple(q) for q in x["pred"]], "n_invalid": 0}
                     for x in load_jsonl(f"outputs/{run}/seed_{s}/test_predictions.jsonl")]) for s in seeds]
        res = {"seeds": len(seeds), **{k: round(S.mean(m["quad"][k] for m in ms), 2) for k in ("precision", "recall", "f1")},
               "by_type_f1": {t: round(S.mean(m["by_implicit_type"].get(t, {"f1": 0})["f1"] for m in ms), 2)
                              for t in ("EA-EO", "EA-IO", "IA-EO", "IA-IO")}}
        r["test"][arm] = res
        print(f"   {arm:9s} n={res['seeds']:2d}  P {res['precision']:5.1f} R {res['recall']:5.1f} F1 {res['f1']:5.2f} | "
              + " ".join(f"{v:5.1f}" for v in res["by_type_f1"].values()))
json.dump(R, open("outputs/hg_analysis.json", "w"), indent=1, ensure_ascii=False)
