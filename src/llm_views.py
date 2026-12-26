"""Multi-view LLM labelling (arm q32v of notes/PREREG_llm_study_2026-12-20.md): one LLM, K element orders x S sampled answers per review,
a quad is kept when at least `vote_min` of the K x S answers contain it (default majority of 25 = 13) and its explicit spans occur in the text
(same grounding filter as the pool of the method and as src/llm_asqp.py label).

    python src/llm_views.py label --dataset rest --in data/aug/acos_rest_pool_train.jsonl --out data/aug/ls_rest_q32v.jsonl \
        --hf_model <folder of the chat model> --shots 10 --shot_seed 42 --orders 5 --samples 5 --temp 0.7 --hf_batch 4
    add --backend vllm to sample with vLLM instead of HF generate (same prompts and sampling parameters, src/vllm_sampler.py)
    add --limit 300 for a pilot (writes timing: seconds per order and an extrapolation to the whole pool).

A view = (element order, sample): the prompt names the quadruple elements in one of 5 fixed orders (the shots are rewritten in that order, the answer is
parsed back to the canonical (category, aspect, opinion, polarity)); each prompt is sampled `samples` times at temperature `temp`.
Writes <out> (same schema as llm_asqp label), <out>.report.json and <out>.views_cache.jsonl (every raw answer, so a run can be re-voted without the GPU).
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asqp_common import NULL, clean_span, load_jsonl, quad_tuple  # noqa: E402
from aug.st_scorer import as_quads, found, write_jsonl  # noqa: E402
from llm_asqp import DATA, DOMAIN, POLARITIES, inventory  # noqa: E402
import vllm_sampler as VS  # noqa: E402  (vllm itself is imported only by --backend vllm)

CANON = ("category", "aspect", "opinion", "polarity")
ORDERS = [("category", "aspect", "opinion", "polarity"), ("aspect", "opinion", "category", "polarity"),
          ("opinion", "aspect", "polarity", "category"), ("polarity", "category", "aspect", "opinion"),
          ("aspect", "category", "polarity", "opinion")]
HELP = {"category": "category: exactly one of: {cats}",
        "aspect": 'aspect: the words of the review that name the target, copied exactly; "null" if the target is implicit',
        "opinion": 'opinion: the words of the review that express the opinion, copied exactly; "null" if the opinion is implicit',
        "polarity": "polarity: positive, negative or neutral"}
PROMPT = """You extract aspect sentiment quadruples from {domain} reviews.
A quadruple is [{order}]:
{fields}
A review can have several quadruples. Copy spans verbatim from the review (same spelling and spacing); do not translate.
{shots}Answer with one JSON object only, mapping each review number to its list of quadruples, e.g. {{"1": [[{example}]], "2": []}}.

Reviews:
{reviews}"""


def shots_block(train, k, seed, order):
    import random
    if not k:
        return ""
    ex = random.Random(seed).sample(train, k)
    idx = [CANON.index(e) for e in order]
    lines = [f'Review: {x["text"]}\nQuadruples: {json.dumps([[list(quad_tuple(q))[i] for i in idx] for q in x["quads"]], ensure_ascii=False)}' for x in ex]
    return "Examples:\n" + "\n\n".join(lines) + "\n\n"


def build_prompt(d, cats, shots_by_order, chunk, o):
    order = ORDERS[o]
    ex = {"category": json.dumps(cats[0]), "aspect": '"..."', "opinion": '"..."', "polarity": '"positive"'}
    return PROMPT.format(domain=DOMAIN[d], order=", ".join(order), fields="\n".join("- " + HELP[e].format(cats=", ".join(cats)) for e in order),
                         shots=shots_by_order[o], example=", ".join(ex[e] for e in order),
                         reviews="\n".join(f"{j + 1}. {x['text']}" for j, x in enumerate(chunk)))


def is_json(output):
    """False when the answer holds no complete JSON object (cut at the length cap or malformed): parse() then finds no quad for any of its reviews."""
    m = re.search(r"\{.*\}", output, re.S)
    try:
        return bool(m) and isinstance(json.loads(m.group(0)), dict)
    except json.JSONDecodeError:
        return False


def parse(output, n, cats, order):
    """{index: [canonical (category, aspect, opinion, polarity), ...]}; invalid tuples are dropped."""
    m = re.search(r"\{.*\}", output, re.S)
    res = {i: [] for i in range(1, n + 1)}
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return res
    pos = {e: i for i, e in enumerate(order)}
    for k, quads in obj.items():
        if not str(k).isdigit() or int(k) not in res or not isinstance(quads, list):
            continue
        for q in quads:
            if not (isinstance(q, list) and len(q) == 4 and all(isinstance(v, str) for v in q)):
                continue
            c, a, o, p = (clean_span(q[pos[e]]) for e in CANON)
            if c not in cats or p.lower() not in POLARITIES:
                continue
            a = NULL if a.lower() in ("null", "none", "") else a
            o = NULL if o.lower() in ("null", "none", "") else o
            res[int(k)].append((c, a, o, p.lower()))
    return res


def sample(model, tok, prompts, batch, max_new, n, temp, top_p, seed):
    """n sampled answers per prompt, longest prompts first; returns {prompt: [n strings]}."""
    import torch
    dev = next(model.parameters()).device
    out, t0 = {}, time.time()
    todo = sorted(dict.fromkeys(prompts), key=len, reverse=True)
    for bi, i in enumerate(range(0, len(todo), batch)):
        part = todo[i:i + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in part]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        torch.manual_seed(seed + bi)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=top_p, num_return_sequences=n, pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        dec = tok.batch_decode(gen[:, L:], skip_special_tokens=True)
        for j, p in enumerate(part):
            out[p] = dec[j * n:(j + 1) * n]
        print(f"views: {min(i + batch, len(todo))}/{len(todo)} prompts, {time.time() - t0:.0f}s", flush=True)
    return out


def merge(a):
    """Concatenate the shard outputs in the order of the pool file, give the texts consecutive ids and sum the reports."""
    pool_pos = {x["id"]: i for i, x in enumerate(load_jsonl(ROOT / a.inp))}
    rows = [r for f in a.shards for r in load_jsonl(f)]
    rows.sort(key=lambda r: pool_pos[r["meta"]["source"]])
    for i, r in enumerate(rows):
        r["id"] = f"llm-{i:05d}"
    write_jsonl(Path(a.out), rows)
    reps = [json.load(open(Path(f).with_suffix(".report.json"))) for f in a.shards]
    rep = {"in": a.inp, "shards": len(a.shards), "texts_in": sum(r["texts_in"] for r in reps), "texts_out": len(rows), "quads_out": sum(len(r["quads"]) for r in rows),
           "dropped_ungrounded": sum(r["dropped_ungrounded"] for r in reps), "orders": reps[0]["orders"], "samples": reps[0]["samples"], "temp": reps[0]["temp"],
           "vote_min": reps[0]["vote_min"], "model": reps[0]["model"], "method": "llm_views"}
    json.dump(rep, open(Path(a.out).with_suffix(".report.json"), "w"), indent=1)
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label", "merge"])
    ap.add_argument("--dataset", choices=sorted(DATA), required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf_model", default="")
    ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--shot_seed", type=int, default=42)
    ap.add_argument("--shot_split", default="train")
    ap.add_argument("--per_call", type=int, default=10)
    ap.add_argument("--orders", type=int, default=5)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--sample_seed", type=int, default=42)
    ap.add_argument("--vote_min", type=int, default=0, help="0 = majority of orders x samples")
    ap.add_argument("--hf_batch", type=int, default=4, help="prompts per generate() call (each gives --samples answers)")
    ap.add_argument("--hf_max_new", type=int, default=1024, help="length cap of one answer, both backends (700 until 2026-12-24, which cut about a third of the Vi answers of Qwen2.5-32B)")
    ap.add_argument("--backend", choices=["hf", "vllm", "fpt"], default="hf")
    ap.add_argument("--fpt_model", default="", help="fpt: model id on the FPT AI Marketplace (src/fpt_api.py; thinking off, free models only unless FPT_MAX_USD is set)")
    ap.add_argument("--rpm", type=int, default=90, help="fpt: highest number of requests per minute; lowered and raised with the limit of the server")
    ap.add_argument("--workers", type=int, default=16, help="fpt: requests in flight")
    ap.add_argument("--gpu_util", type=float, default=0.92, help="vllm: share of the GPU memory it may take")
    ap.add_argument("--vllm_block", type=int, default=256, help="vllm: prompts per generate() call; the cache is written after each")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="", help="K/N: label only the K-th (1-based) of N contiguous slices of the input, so one run fits a Kaggle session")
    ap.add_argument("--shards", nargs="*", default=[], help="merge: the shard outputs (jsonl) of one pool")
    a = ap.parse_args()
    d = a.dataset
    if a.cmd == "merge":
        return merge(a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)  # before the model is loaded: a missing folder must not cost a model load
    if a.backend == "fpt":
        if not a.fpt_model:
            ap.error("--backend fpt needs --fpt_model")
        a.hf_model = f"fpt/{a.fpt_model}"  # the name in the cache keys and the report
    if not a.hf_model:
        ap.error("label needs --hf_model")
    cats = inventory(d)
    train = load_jsonl(ROOT / DATA[d] / f"{a.shot_split}.jsonl")
    items = load_jsonl(ROOT / a.inp)[:a.limit or None]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        lo, hi = (k - 1) * len(items) // n, k * len(items) // n
        items = items[lo:hi]
        print(f"shard {k}/{n}: texts {lo}..{hi}", flush=True)
    orders = list(range(a.orders))
    shots = {o: shots_block(train, a.shots, a.shot_seed, ORDERS[o]) for o in orders}
    chunks = [items[i:i + a.per_call] for i in range(0, len(items), a.per_call)]
    prompts = {(ci, o): build_prompt(d, cats, shots, chunk, o) for ci, chunk in enumerate(chunks) for o in orders}
    vote_min = a.vote_min or (a.orders * a.samples) // 2 + 1
    cache_path = Path(a.out).with_suffix(".views_cache.jsonl")
    cache = VS.read_cache(cache_path)
    tag = {"hf": "", "vllm": f"vllm|{a.hf_max_new}|", "fpt": f"fpt|{a.hf_max_new}|"}[a.backend]  # hf keys unchanged; answers of the two backends or of two caps never mix
    key = lambda p: hashlib.sha256(f"{tag}{a.hf_model}|{a.temp}|{a.top_p}|{a.samples}|{a.sample_seed}|{p}".encode()).hexdigest()  # noqa: E731
    need = [p for p in dict.fromkeys(prompts.values()) if key(p) not in cache]
    timing, stats = {}, {}
    if need and a.backend == "vllm":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.hf_model)
        ids = {p: tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for p in need}
        gen = VS.defaults(a.hf_model)
        print(f"vllm: {len(need)} prompts, longest {max(map(len, ids.values()))} tokens, {gen}", flush=True)
        t0 = time.time()
        llm = VS.load(a.hf_model, max(map(len, ids.values())) + a.hf_max_new + 8, a.gpu_util)
        timing["load_s"] = round(time.time() - t0, 1)
        with open(cache_path, "a", encoding="utf-8") as cf:
            for o in orders:
                part = list(dict.fromkeys(p for (ci, oo), p in prompts.items() if oo == o and key(p) not in cache))
                if not part:
                    continue
                t1 = time.time()
                for p, outs in VS.sample(llm, part, [ids[p] for p in part], a.samples, a.temp, a.top_p, a.hf_max_new, a.sample_seed + 1000 * o, gen,
                                         block=a.vllm_block, label=f"order {o + 1}/{len(orders)}", stats=stats):
                    cache[key(p)] = outs
                    cf.write(json.dumps({"key": key(p), "outputs": outs}, ensure_ascii=False) + "\n")
                    cf.flush()
                timing[f"order{o}_s"] = round(time.time() - t1, 1)
                timing[f"order{o}_prompts"] = len(part)
    elif need and a.backend == "fpt":
        import fpt_api
        client = fpt_api.Client(a.fpt_model, rpm=a.rpm, workers=a.workers)
        with open(cache_path, "a", encoding="utf-8") as cf:
            for o in orders:
                part = list(dict.fromkeys(p for (ci, oo), p in prompts.items() if oo == o and key(p) not in cache))
                if not part:
                    continue
                t1 = time.time()
                jobs = [(p, dict(prompt=p, temperature=a.temp, max_tokens=a.hf_max_new, n=a.samples, top_p=a.top_p)) for p in part]
                for p, r in client.run(jobs, label=f"order {o + 1}/{len(orders)}"):
                    cache[key(p)] = r["outputs"]
                    cf.write(json.dumps({"key": key(p), "outputs": r["outputs"], "finish": r["finish"], "usage": r["usage"]}, ensure_ascii=False) + "\n")
                    cf.flush()
                timing[f"order{o}_s"] = round(time.time() - t1, 1)
                timing[f"order{o}_prompts"] = len(part)
        stats = client.stats
    elif need:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.hf_model, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(a.hf_model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
        timing["load_s"] = round(time.time() - t0, 1)
        with open(cache_path, "a", encoding="utf-8") as cf:
            for o in orders:  # one order at a time, so the timing of each order is known
                part = [p for (ci, oo), p in prompts.items() if oo == o and key(p) not in cache]
                if not part:
                    continue
                t1 = time.time()
                got = sample(model, tok, part, a.hf_batch, a.hf_max_new, a.samples, a.temp, a.top_p, a.sample_seed + 1000 * o)
                timing[f"order{o}_s"] = round(time.time() - t1, 1)
                timing[f"order{o}_prompts"] = len(part)
                for p, outs in got.items():
                    cache[key(p)] = outs
                    cf.write(json.dumps({"key": key(p), "outputs": outs}, ensure_ascii=False) + "\n")
                cf.flush()
    # vote
    out, dropped, per_view_quads, n_views = [], 0, collections.Counter(), a.orders * a.samples
    votes_by_item = [collections.Counter() for _ in items]
    n_answers = no_json = 0
    for (ci, o), p in prompts.items():
        chunk = chunks[ci]
        for s_out in cache[key(p)]:
            n_answers += 1
            no_json += not is_json(s_out)
            res = parse(s_out, len(chunk), set(cats), ORDERS[o])
            for j in range(len(chunk)):
                qs = set(res[j + 1])
                per_view_quads[o] += len(qs)
                votes_by_item[ci * a.per_call + j].update(qs)
    for x, votes in zip(items, votes_by_item):
        keep = [q for q, c in votes.items() if c >= vote_min and found(q[1], x["text"]) and found(q[2], x["text"])]
        dropped += sum(1 for q, c in votes.items() if c >= vote_min) - len(keep)
        if keep:
            out.append({"id": f"llm-{len(out):05d}", "text": x["text"], "quads": as_quads(sorted(keep)), "meta": {"method": "llm_views", "source": x["id"]}})
    write_jsonl(Path(a.out), out)
    rep = {"in": a.inp, "texts_in": len(items), "texts_out": len(out), "quads_out": sum(len(x["quads"]) for x in out), "dropped_ungrounded": dropped,
           "orders": a.orders, "samples": a.samples, "temp": a.temp, "vote_min": vote_min, "views": n_views, "model": a.hf_model, "backend": a.backend, "max_new": a.hf_max_new,
           "answers_without_json": no_json, "answers": n_answers, "sampler_stats": stats,
           "quads_per_view": {str(o): round(per_view_quads[o] / max(1, len(items) * a.samples), 2) for o in orders}, "timing": timing}
    if timing and len(items):
        total = sum(v for k, v in timing.items() if k.endswith("_s") and k.startswith("order"))
        rep["seconds_per_text_all_views"] = round(total / len(items), 3)
        rep["extrapolation_pool_hours"] = {"48513_texts": round(total / len(items) * 48513 / 3600, 1)}
    json.dump(rep, open(Path(a.out).with_suffix(".report.json"), "w"), indent=1)
    print(json.dumps(rep))
    if no_json > 0.05 * n_answers:
        print(f"WARNING: {no_json}/{n_answers} answers hold no complete JSON, their reviews lost those votes; is --hf_max_new {a.hf_max_new} too low?", flush=True)


if __name__ == "__main__":
    main()
