"""Differences in test quad F1 with three 95 % intervals: over seeds (Welch), over resampled test reviews (runs fixed), over seeds and reviews. Descriptive; reads predictions whose
registered analyses are done. Writes the LaTeX rows of Table tab:boot and prints the cross-implementation comparisons of the released Paraphrase code.
    python3 experiments/bootstrap_table.py > outputs/_analysis/bootstrap_table.txt
"""
import json
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy import stats

A = (42, 123, 2024, 7, 99); T = A + (11, 13, 17, 19, 23); X = T + (29, 31, 37, 41, 43, 47, 53, 59)
B, K = 10000, 20  # 20 batches of 10,000 samples: the limits vary by about 0.01 between repetitions
D = ("vi", "rest", "laptop")


@lru_cache(None)
def load(run, seeds):
    sp = (lambda s: re.sub(r"\s+", "", s)) if run.startswith("op_") else (lambda s: s)  # released code: spaces removed on both sides
    out = []
    for s in seeds:
        rows = sorted((json.loads(x) for x in open(f"outputs/{run}/seed_{s}/test_predictions.jsonl", encoding="utf-8") if x.strip()), key=lambda r: str(r["id"]))
        g = [({tuple(map(sp, q)) for q in r["gold"]}, {tuple(map(sp, q)) for q in r["pred"]}) for r in rows]
        out.append([(len(a & b), len(a) + len(b)) for a, b in g])
    return np.array(out, float)


f1 = lambda c: 200 * c[:, :, 0].sum(1) / c[:, :, 1].sum(1)


def contrast(a0, b0):
    a, b = load(*a0), load(*b0); m = a.shape[1]; x, y = f1(a), f1(b)
    ci = stats.ttest_ind(x, y, equal_var=False).confidence_interval()
    rng = np.random.default_rng(zlib.crc32(repr((a0, b0)).encode())); rv, bo = [], []
    R = lambda M: np.take_along_axis(M, rng.integers(0, M.shape[0], (M.shape[0], B)), 0).mean(0)
    for _ in range(K):
        w = rng.multinomial(m, [1 / m] * m, size=B).astype(float).T
        fa, fb = (200 * (c[:, :, 0] @ w) / (c[:, :, 1] @ w) for c in (a, b))
        rv.append(fa.mean(0) - fb.mean(0)); bo.append(R(fa) - R(fb))
    q = lambda z: tuple(np.percentile(np.concatenate(z), [2.5, 97.5]))
    return x.mean() - y.mean(), (ci.low, ci.high), q(rv), q(bo)


own = lambda d: (f"cv_{d}_v2", A if d == "vi" else X)
plain = lambda d: ("cf_none", T) if d == "vi" else (f"ac_{d}_none", X)
base = lambda d: ("cf_none", T) if d == "vi" else (f"ac_{d}_none", T)
en = lambda f: (lambda d: None if d == "vi" else f(d))
q35 = lambda k: (lambda d: (f"llm35/{d}_{k}", A))
op = lambda k: en(lambda d: (f"op_{d}_{k}", A))
ROWS = [
    ("Compact student (reimplementation)", None, None),
    ("Proposed $-$ unaugmented", own, plain),
    ("Proposed $-$ tuned", own, en(lambda d: (f"e1_{d}_tuned", X))),
    ("Proposed $-$ Copy", own, lambda d: (f"cp_{d}_copy", A if d == "vi" else X)),
    ("Proposed $-$ MvP", own, lambda d: ("cf_mvp", A) if d == "vi" else (f"al_{d}_mvp", X)),
    ("Proposed $-$ without pool", own, en(lambda d: (f"e4_{d}_ada", X))),
    ("GPT-6 Luna as writer $-$ unaugmented", lambda d: (f"gr_{d}", A), base),
    ("Qwen4 as writer $-$ unaugmented", lambda d: (f"qr_{d}", A), base),
    ("Labels of Qwen3.5-9B $-$ proposed", lambda d: (f"ls_{d}_ft", A), lambda d: (f"cv_{d}_v2", A)),
    ("Released Paraphrase code", None, None),
    ("Proposed $-$ gold only", op("propt"), op("none")),  # propt: text order, the complete method; prop: stored order, run first
    ("Proposed $-$ Copy", op("propt"), op("copy")),
    ("Proposed $-$ stored order", op("propt"), op("prop")),
    ("Stored order $-$ gold only", op("prop"), op("none")),
    ("Stored order $-$ Copy", op("prop"), op("copy")),
    ("Copy $-$ gold only", op("copy"), op("none")),
    ("Proposed (reimpl.) $-$ gold only", own, op("none")),
    ("Qwen3.5-9B", None, None),
    ("MvP labels $-$ gold only", q35("mvpt"), q35("none")),
    ("MvP labels $-$ Copy", q35("mvpt"), q35("copy")),
    ("Own labels $-$ gold only", q35("prop"), q35("none")),
    ("Own labels $-$ Copy", q35("prop"), q35("copy")),
]
def job(p):
    return p, contrast(*p)


if __name__ == "__main__":
    pairs = [(a(d), b(d)) for _, a, b in ROWS if a for d in D if a(d) and b(d)]
    with ProcessPoolExecutor(6) as ex:
        res = dict(ex.map(job, pairs))
    tx = lambda v: f"{v:.{2 if abs(v) < .1 else 1}f}".replace("-", "$-$")  # two decimals near zero
    tex = []
    for name, a, b in ROWS:
        if a is None:
            tex.append(f"\\midrule\n\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\"); print(f"== {name}"); continue
        cells = []
        for d in D:
            u, v = a(d), b(d)
            if u is None or v is None:
                cells += ["--", "--"]; continue
            m, s, r, j = res[u, v]
            print(f"{d:6s} {name:42s} {m:+.2f} seeds [{s[0]:+.2f}, {s[1]:+.2f}] reviews [{r[0]:+.2f}, {r[1]:+.2f}] both [{j[0]:+.2f}, {j[1]:+.2f}] n {len(u[1])}/{len(v[1])}")
            cells += [f"{tx(r[0])}, {tx(r[1])}", f"{tx(j[0])}, {tx(j[1])}"]
        tex.append(f"{name} & " + " & ".join(cells) + r" \\")
    print("== cross-implementation comparisons")
    for d in D[1:]:
        for n, a, b in (("released gold - reimpl. gold (10)", (f"op_{d}_none", A), (f"ac_{d}_none", T)), ("MvP (18) - released gold", (f"al_{d}_mvp", X), (f"op_{d}_none", A)), ("reimpl. Copy (18) - released gold", (f"cp_{d}_copy", X), (f"op_{d}_none", A)),
                        ("Gemma-7B, gold - compact proposed", (f"llm/{d}_none", A), (f"cv_{d}_v2", A))):
            try:
                m, s, r, j = contrast(a, b)
            except FileNotFoundError:
                continue
            print(f"{d:6s} {n:42s} {m:+.2f} seeds [{s[0]:+.2f}, {s[1]:+.2f}] reviews [{r[0]:+.2f}, {r[1]:+.2f}] both [{j[0]:+.2f}, {j[1]:+.2f}]")
        for n, r, o in (("stored order", (f"ab_{d}_deford", A), "prop"), ("text order", (f"cv_{d}_v2", X), "propt")):  # difference of the gains, same quad order in both
            L = [(1, f1(load(*r))), (-1, f1(load(f"ac_{d}_none", X))), (-1, f1(load(f"op_{d}_{o}", A))), (1, f1(load(f"op_{d}_none", A)))]
            m = sum(s * x.mean() for s, x in L); v = [x.var(ddof=1) / len(x) for _, x in L]; se = sum(v) ** .5; df = sum(v) ** 2 / sum(a * a / (len(x) - 1) for a, (_, x) in zip(v, L)); h = stats.t.ppf(.975, df) * se
            print(f"{d:6s} {'gain reimpl. - gain released, ' + n:42s} {m:+.2f} seeds [{m - h:+.2f}, {m + h:+.2f}]")
    open("outputs/_analysis/bootstrap_table.tex", "w").write("\n".join(tex) + "\n")
