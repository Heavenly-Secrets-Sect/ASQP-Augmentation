"""Arm ft of notes/PREREG_llm_study_2026-12-20.md: a Qwen2.5-7B LoRA fine-tuned on the GOLD train set (llm/inlg.py train --profile qwen --element_orders 5 --keep_adapter)
labels the pool with 25 views (5 field orders x 5 samples at T 0.7); a quad is kept when >= vote_min (default 13 of 25) views contain it and its explicit spans occur in the text.

    python llm/ft_views.py label --dataset rest --adapter outputs/ft_rest/seed_42/adapter --model <base model folder> \
        --in data/aug/acos_rest_pool_train.jsonl --out data/aug/ls_rest_ft.jsonl [--shard K/N] [--limit N]

Same output schema, report and raw-answer cache as src/llm_views.py (the votes can be recomputed without the GPU). The adapter is merged into the base weights for sampling.
"""
import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "llm"))
sys.path.insert(0, str(ROOT / "src"))
import inlg as I  # noqa: E402
from asqp_common import load_jsonl  # noqa: E402
from aug.st_scorer import as_quads, found, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label"])
    ap.add_argument("--dataset", required=True, choices=sorted(I.DATASETS))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", required=True, help="base model folder (the one the adapter was trained on)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orders", type=int, default=5)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--sample_seed", type=int, default=42)
    ap.add_argument("--vote_min", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16, help="prompts per generate() call (each gives --samples answers)")
    ap.add_argument("--max_new", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--offline", type=int, default=1)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)  # before the model is loaded
    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao
    peft.import_utils.is_torchao_available = peft.tuners.lora.torchao.is_torchao_available = lambda: False  # the image ships torchao 0.10, peft wants > 0.16; unused here
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    I.use_profile("qwen")
    d = a.dataset
    labels = I.Labels(d)
    items = load_jsonl(ROOT / a.inp)[:a.limit or None]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        items = items[(k - 1) * len(items) // n: k * len(items) // n]
    orders = I.EL_ORDERS[:a.orders]
    vote_min = a.vote_min or (a.orders * a.samples) // 2 + 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left", local_files_only=bool(a.offline))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, local_files_only=bool(a.offline)).to(dev)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
    timing = {"load_s": round(time.time() - t0, 1)}
    stop = I.end_ids(tok)
    cache_path = Path(a.out).with_suffix(".views_cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            cache[r["key"]] = r["outputs"]
    key = lambda p: hashlib.sha256(f"{a.adapter}|{a.temp}|{a.top_p}|{a.samples}|{a.sample_seed}|{p}".encode()).hexdigest()  # noqa: E731
    answers = collections.defaultdict(list)  # item index -> list of the 25 generations
    with open(cache_path, "a", encoding="utf-8") as cf:
        for oi, order in enumerate(orders):
            prompts = [I.prompt(d, x["text"], order) for x in items]
            todo = [i for i, p in enumerate(prompts) if key(p) not in cache]
            t1 = time.time()
            todo.sort(key=lambda i: len(prompts[i]), reverse=True)
            for bi, s in enumerate(range(0, len(todo), a.batch)):
                part = todo[s:s + a.batch]
                enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                torch.manual_seed(a.sample_seed + 1000 * oi + bi)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=a.top_p, num_return_sequences=a.samples,
                                         eos_token_id=stop, pad_token_id=tok.pad_token_id)
                dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for j, i in enumerate(part):
                    outs = dec[j * a.samples:(j + 1) * a.samples]
                    cache[key(prompts[i])] = outs
                    cf.write(json.dumps({"key": key(prompts[i]), "outputs": outs}, ensure_ascii=False) + "\n")
                cf.flush()
                print(f"views order {oi + 1}/{len(orders)}: {min(s + a.batch, len(todo))}/{len(todo)} prompts, {time.time() - t1:.0f}s", flush=True)
            timing[f"order{oi}_s"] = round(time.time() - t1, 1)
            for i, p in enumerate(prompts):
                answers[i] += cache[key(p)]
    out, dropped, invalid = [], 0, 0
    for i, x in enumerate(items):
        votes = collections.Counter()
        for g in answers[i]:
            quads, bad = labels.parse(g)
            invalid += bad
            votes.update(set(quads))
        keep = [q for q, c in votes.items() if c >= vote_min and found(q[1], x["text"]) and found(q[2], x["text"])]
        dropped += sum(1 for q, c in votes.items() if c >= vote_min) - len(keep)
        if keep:
            out.append({"id": f"llm-{len(out):05d}", "text": x["text"], "quads": as_quads(sorted(keep)), "meta": {"method": "ft_views", "source": x["id"]}})
    write_jsonl(Path(a.out), out)
    total = sum(v for k2, v in timing.items() if k2.startswith("order"))
    rep = {"in": a.inp, "texts_in": len(items), "texts_out": len(out), "quads_out": sum(len(x["quads"]) for x in out), "dropped_ungrounded": dropped, "invalid_answers": invalid,
           "orders": a.orders, "samples": a.samples, "temp": a.temp, "vote_min": vote_min, "model": a.model, "adapter": a.adapter, "timing": timing,
           "seconds_per_text_all_views": round(total / max(1, len(items)), 3)}
    json.dump(rep, open(Path(a.out).with_suffix(".report.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
