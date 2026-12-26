"""GPT-4.1-mini as an ASQP model: (a) a direct LLM baseline on the test set, (b) an LLM labeller for the GPT pool.

    python src/llm_asqp.py predict --dataset rest --shots 0  --out_dir outputs/llm_gpt_rest_0shot
    python src/llm_asqp.py predict --dataset rest --shots 10 --shot_seed 42 --out_dir outputs/llm_gpt_rest_10shot/seed_42
    python src/llm_asqp.py label   --dataset rest --in data/aug/acos_rest_pool_train.jsonl --out data/aug/ll_rest_gpt.jsonl
    add --max_calls 3 for a smoke test (cost of a few cents); --estimate prints the expected cost and makes no call.

Prompt: the task definition, the full category inventory of the dataset (train + dev + test, as for every model in
the study), the polarity set, "null" for an implicit aspect or opinion, spans copied verbatim from the review, and
(few-shot) k labelled training reviews sampled with --shot_seed. Reviews are sent --per_call at a time and the model
answers one JSON object {"1": [[category, aspect, opinion, polarity], ...], ...}. Temperature 0. Invalid tuples
(unknown category or polarity, malformed) are dropped and counted.
predict writes test_predictions.jsonl in the schema of src/train_paraphrase.py (gold from the dataset) and
metrics.json; label keeps, like mvd.py select, only quads whose explicit spans occur in the text as whole words and
drops texts left without a quad. Every call is cached (<out>.llm_cache.jsonl) and charged to the spend ledger of
src/aug/quadra.py (OPENAI_MAX_USD).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asqp_common import NULL, clean_span, load_jsonl, quad_tuple, score  # noqa: E402
from aug.quadra import PRICES, load_env, openai_chat  # noqa: E402
from aug.st_scorer import as_quads, found, write_jsonl  # noqa: E402

DATA = {"vi": "data/restaurant_v1", "rest": "data/acos/rest", "laptop": "data/acos/laptop"}
DOMAIN = {"vi": "restaurant (Vietnamese reviews)", "rest": "restaurant", "laptop": "laptop"}
POLARITIES = ["positive", "negative", "neutral"]
MODEL = "gpt-4.1-mini-2025-04-14"

PROMPT = """You extract aspect sentiment quadruples from {domain} reviews.
A quadruple is [category, aspect, opinion, polarity]:
- category: exactly one of: {cats}
- aspect: the words of the review that name the target, copied exactly; "null" if the target is implicit
- opinion: the words of the review that express the opinion, copied exactly; "null" if the opinion is implicit
- polarity: positive, negative or neutral
A review can have several quadruples. Copy spans verbatim from the review (same spelling and spacing); do not translate.
{shots}Answer with one JSON object only, mapping each review number to its list of quadruples, e.g. {{"1": [["{ex_cat}", "...", "...", "positive"]], "2": []}}.

Reviews:
{reviews}"""


def inventory(d):
    return sorted({q["category"] for s in ("train", "dev", "test") for x in load_jsonl(ROOT / DATA[d] / f"{s}.jsonl")
                   for q in x["quads"]})


def shots_block(train, k, seed):
    if not k:
        return ""
    ex = random.Random(seed).sample(train, k)
    lines = [f'Review: {x["text"]}\nQuadruples: {json.dumps([list(quad_tuple(q)) for q in x["quads"]], ensure_ascii=False)}'
             for x in ex]
    return "Examples:\n" + "\n\n".join(lines) + "\n\n"


def parse(output, n, cats):
    """{index: [tuple, ...]} and the number of invalid tuples."""
    m = re.search(r"\{.*\}", output, re.S)
    bad, res = 0, {i: [] for i in range(1, n + 1)}
    try:
        obj = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return res, n
    for k, quads in obj.items():
        if not str(k).isdigit() or int(k) not in res or not isinstance(quads, list):
            continue
        for q in quads:
            if not (isinstance(q, list) and len(q) == 4 and all(isinstance(v, str) for v in q)):
                bad += 1
                continue
            c, a, o, p = (clean_span(v) for v in q)
            if c not in cats or p.lower() not in POLARITIES:
                bad += 1
                continue
            a = NULL if a.lower() in ("null", "none", "") else a
            o = NULL if o.lower() in ("null", "none", "") else o
            res[int(k)].append((c, a, o, p.lower()))
    return res, bad


def hf_generate(model_path, prompts, batch, max_new, cache, model_id):
    """Greedy answers of a local chat model for every prompt not yet in the cache; {prompt: output}. Longest prompts
    first, so a batch has similar lengths and the first batch shows the peak memory."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    todo = [p for p in dict.fromkeys(prompts) if hashlib.sha256(f"{model_id}|0|{p}".encode()).hexdigest() not in cache]
    out = {}
    if todo:
        tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
        todo.sort(key=len, reverse=True)
        t0 = time.time()
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in part]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for p, g in zip(part, gen):
                out[p] = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"hf: {min(i + batch, len(todo))}/{len(todo)} prompts, {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["predict", "label"])
    ap.add_argument("--dataset", choices=sorted(DATA), required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--in", dest="inp", help="label: texts to label (JSONL with id, text)")
    ap.add_argument("--out", help="label: output JSONL")
    ap.add_argument("--out_dir", help="predict: run folder")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--shot_seed", type=int, default=42)
    ap.add_argument("--shot_split", default="train", help="file (without .jsonl) of the dataset folder the shot reviews are drawn from; inner_train for scoring on inner_dev (no shot may be a scored review)")
    ap.add_argument("--per_call", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_calls", type=int, default=0)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--backend", choices=["openai", "hf", "fpt"], default="openai")
    ap.add_argument("--fpt_model", help="fpt backend: model id on the FPT AI Marketplace (src/fpt_api.py; thinking off, temperature 0, free models only unless FPT_MAX_USD is set)")
    ap.add_argument("--rpm", type=int, default=90, help="fpt backend: highest number of requests per minute; lowered and raised with the limit of the server")
    ap.add_argument("--hf_model", help="hf backend: local folder or hub id of a chat model (greedy decoding, bf16)")
    ap.add_argument("--hf_batch", type=int, default=16, help="hf backend: prompts per generate() call")
    ap.add_argument("--hf_max_new", type=int, default=1024)
    a = ap.parse_args()
    d = a.dataset
    cats = inventory(d)
    train = load_jsonl(ROOT / DATA[d] / f"{a.shot_split}.jsonl")
    items = load_jsonl(ROOT / DATA[d] / f"{a.split}.jsonl") if a.cmd == "predict" else load_jsonl(ROOT / a.inp)
    shots = shots_block(train, a.shots, a.shot_seed)
    chunks = [items[i:i + a.per_call] for i in range(0, len(items), a.per_call)]
    if a.max_calls:
        chunks = chunks[:a.max_calls]

    def prompt(chunk):
        return PROMPT.format(domain=DOMAIN[d], cats=", ".join(cats), shots=shots, ex_cat=cats[0],
                             reviews="\n".join(f"{j + 1}. {x['text']}" for j, x in enumerate(chunk)))

    if a.estimate:  # about 4 characters per token; output about 25 tokens per expected quad
        pin = sum(len(prompt(c)) for c in chunks) / 4
        pout = sum(len(x.get("quads", [])) or 2 for x in items[:len(chunks) * a.per_call]) * 25 + 10 * len(chunks)
        price = PRICES[MODEL]
        print(json.dumps({"calls": len(chunks), "input_tokens": int(pin), "output_tokens": int(pout),
                          "usd": round(pin / 1e6 * price[0] + pout / 1e6 * price[2], 2)}))
        return
    target = Path(a.out_dir) / "test_predictions.jsonl" if a.cmd == "predict" else Path(a.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    cache_path = target.with_suffix(".llm_cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            cache[r["key"]] = r

    if a.backend == "hf":
        MODEL = a.hf_model
        hf_out = hf_generate(MODEL, [prompt(c) for c in chunks], a.hf_batch, a.hf_max_new, cache, MODEL)

    if a.backend == "fpt":  # every answer is cached as it arrives, so a stopped run continues
        import fpt_api
        MODEL = f"fpt/{a.fpt_model}"
        todo = [(p, dict(prompt=p, temperature=0, max_tokens=a.hf_max_new)) for p in dict.fromkeys(prompt(c) for c in chunks)
                if hashlib.sha256(f"{MODEL}|0|{p}".encode()).hexdigest() not in cache]
        if todo:
            client = fpt_api.Client(a.fpt_model, rpm=a.rpm, workers=a.workers)
            with open(cache_path, "a", encoding="utf-8") as cf:
                for p, r in client.run(todo, label=a.dataset):
                    rec = {"key": hashlib.sha256(f"{MODEL}|0|{p}".encode()).hexdigest(), "model": MODEL, "resolved_model": r["model"], "prompt": p,
                           "output": r["outputs"][0], "finish": r["finish"][0], "usage": r["usage"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    cache[rec["key"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()

    def call(chunk):
        p = prompt(chunk)
        key = hashlib.sha256(f"{MODEL}|0|{p}".encode()).hexdigest()
        if key in cache:
            return cache[key]
        if a.backend == "hf":
            return {"key": key, "model": MODEL, "resolved_model": MODEL, "prompt": p, "output": hf_out[p], "usage": {},
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        load_env(ROOT / ".env")
        resp = openai_chat(MODEL, p, 0)
        return {"key": key, "model": MODEL, "resolved_model": resp.get("model"), "prompt": p,
                "output": resp["choices"][0]["message"]["content"], "usage": resp.get("usage", {}),
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    recs, bad = [], 0
    with open(cache_path, "a", encoding="utf-8") as cf, ThreadPoolExecutor(a.workers) as pool:
        for chunk, rec in zip(chunks, pool.map(call, chunks)):
            if rec["key"] not in cache:
                cache[rec["key"]] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
            res, b = parse(rec["output"], len(chunk), set(cats))
            bad += b
            for j, x in enumerate(chunk):
                recs.append((x, res[j + 1], rec["output"]))
    if a.cmd == "predict":
        rows = [{"id": x["id"], "text": x["text"], "gold": [list(quad_tuple(q)) for q in x["quads"]],
                 "pred": [list(q) for q in dict.fromkeys(p)], "generation": "", "n_invalid": 0} for x, p, _ in recs]
        write_jsonl(target, rows)
        m = score([{"gold": [tuple(q) for q in r["gold"]], "pred": [tuple(q) for q in r["pred"]], "n_invalid": 0}
                   for r in rows])
        json.dump({"test": m, "invalid_tuples": bad, "args": vars(a), "categories": cats},
                  open(Path(a.out_dir) / "metrics.json", "w"), indent=1, ensure_ascii=False)
        json.dump({"args": {**vars(a), "test_path": str(Path(DATA[d]) / f"{a.split}.jsonl"), "model": MODEL}},
                  open(Path(a.out_dir) / "run_config.json", "w"), indent=1)
        print(json.dumps({"reviews": len(rows), "quad_f1": round(m["quad"]["f1"], 2), "invalid_tuples": bad}))
    else:
        out, dropped = [], 0
        for x, p, _ in recs:
            keep = [q for q in dict.fromkeys(p) if found(q[1], x["text"]) and found(q[2], x["text"])]
            dropped += len(set(p)) - len(keep)
            if keep:
                out.append({"id": f"llm-{len(out):05d}", "text": x["text"], "quads": as_quads(keep),
                            "meta": {"method": "gpt_label", "source": x["id"]}})
        write_jsonl(target, out)
        rep = {"in": a.inp, "texts_in": len(recs), "texts_out": len(out), "quads_out": sum(len(x["quads"]) for x in out),
               "dropped_ungrounded": dropped, "invalid_tuples": bad, "model": MODEL}
        json.dump(rep, open(target.with_suffix(".report.json"), "w"), indent=1)
        print(json.dumps(rep))


if __name__ == "__main__":
    main()
