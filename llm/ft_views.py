"""Arm ft of notes/PREREG_llm_study_2026-12-20.md: an LLM with LoRA fine-tuned on the GOLD train set (llm/inlg.py train --profile <P> --element_orders 5 --keep_adapter;
P = qwen35, Qwen3.5-9B, since experiments/PREREG_qwen35_2026-12-27.md; qwen, Qwen2.5-7B, before)
labels the pool with 25 views (5 field orders x 5 samples at T 0.7); a quad is kept when >= vote_min (default 13 of 25) views contain it and its explicit spans occur in the text.

    python llm/ft_views.py label --dataset rest --adapter outputs/ft_rest/seed_42/adapter --model <base model folder> \
        --in data/aug/acos_rest_pool_train.jsonl --out data/aug/ls_rest_ft.jsonl [--shard K/N] [--limit N]

Same output schema, report and raw-answer cache as src/llm_views.py (the votes can be recomputed without the GPU). The adapter is merged into the base weights for sampling.

vLLM (src/vllm_sampler.py) samples from the merged weights on disk, so its image needs no peft:
    python llm/ft_views.py merge --dataset rest --adapter <adapter> --model <base> --merged <folder>
    python llm/ft_views.py label ... --backend vllm --merged <folder>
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
import vllm_sampler as VS  # noqa: E402


def load_merged(a, dev):
    """Base model in bf16 (fp32 on CPU) with the adapter merged in."""
    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao
    peft.import_utils.is_torchao_available = peft.tuners.lora.torchao.is_torchao_available = lambda: False  # the image ships torchao 0.10, peft wants > 0.16; unused here
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, local_files_only=bool(a.offline)).to(dev)
    if a.profile != "qwen35":
        return PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
    # Qwen3.5: Unsloth trains the image-and-text class, whose text layers have a longer name. A name that does not fit is only a warning in peft (the base model would
    # label the pool), so the names are mapped here and every tensor of the adapter must find its place.
    from peft import LoraConfig, get_peft_model
    from peft.utils import load_peft_weights, set_peft_model_state_dict
    cfg = LoraConfig.from_pretrained(a.adapter)
    cfg.inference_mode, cfg.target_modules = False, set(I.PROFILES["qwen35"]["lora"])
    pm = get_peft_model(model, cfg)
    sd = {k.replace(".model.language_model.layers.", ".model.layers."): v for k, v in load_peft_weights(a.adapter, device="cpu").items()}
    n_model = sum("lora_" in n for n, _ in pm.named_parameters())
    res = set_peft_model_state_dict(pm, sd)
    if res.unexpected_keys or len(sd) != n_model:
        raise SystemExit(f"adapter does not fit the model: {len(sd)} tensors for {n_model} places, unexpected {res.unexpected_keys[:3]}")
    if not all(bool(p.detach().any()) for n, p in pm.named_parameters() if "lora_B" in n):
        raise SystemExit("a LoRA B matrix is zero after loading: the adapter was not loaded or not trained")
    print(f"adapter: {len(sd)} tensors loaded", flush=True)
    return pm.merge_and_unload().eval()


def merge(a):
    import torch
    from transformers import AutoTokenizer
    if not a.merged:
        raise SystemExit("merge needs --merged")
    load_merged(a, "cuda" if torch.cuda.is_available() else "cpu").save_pretrained(a.merged)
    AutoTokenizer.from_pretrained(a.model, local_files_only=bool(a.offline)).save_pretrained(a.merged)
    print("merged weights:", a.merged, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label", "merge"])
    ap.add_argument("--profile", choices=["qwen", "qwen35"], default="qwen", help="prompt and target form of the adapter; default as before")
    ap.add_argument("--dataset", required=True, choices=sorted(I.DATASETS))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", required=True, help="base model folder (the one the adapter was trained on)")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--merged", default="", help="folder of the merged weights: written by merge, read by label --backend vllm")
    ap.add_argument("--gpu_util", type=float, default=0.92)
    ap.add_argument("--vllm_block", type=int, default=2048, help="vllm: prompts per generate() call; the cache is written after each")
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
    if a.cmd == "merge":
        return merge(a)
    if not (a.inp and a.out) or (a.backend == "vllm" and not a.merged):
        ap.error("label needs --in and --out, and --merged with --backend vllm")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)  # before the model is loaded
    from transformers import AutoTokenizer
    I.use_profile(a.profile)
    d = a.dataset
    labels = I.Labels(d)
    items = load_jsonl(ROOT / a.inp)[:a.limit or None]
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        items = items[(k - 1) * len(items) // n: k * len(items) // n]
    orders = I.EL_ORDERS[:a.orders]
    vote_min = a.vote_min or (a.orders * a.samples) // 2 + 1
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left", local_files_only=bool(a.offline))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    all_prompts = [[I.prompt(d, x["text"], order) for x in items] for order in orders]
    stats = {}
    t0 = time.time()
    if a.backend == "vllm":
        gen_cfg = VS.defaults(a.model, a.profile == "qwen35")  # of the base model, whose generation_config the HF path uses
        ids = {p: tok(p, add_special_tokens=False)["input_ids"] for ps in all_prompts for p in ps}
        print(f"vllm: {len(ids)} prompts, longest {max(map(len, ids.values()))} tokens, {gen_cfg}", flush=True)
        llm = VS.load(a.merged, max(map(len, ids.values())) + a.max_new + 8, a.gpu_util, max_num_seqs=1024,
                      prefix_caching=a.profile != "qwen35", **({"use_replayssm": True} if a.profile == "qwen35" else {}))  # gated delta attention keeps a running state, not a list of keys: nothing to gain, one risk less
    else:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_merged(a, dev)
    timing = {"load_s": round(time.time() - t0, 1)}
    stop = I.end_ids(tok)
    cache_path = Path(a.out).with_suffix(".views_cache.jsonl")
    cache = VS.read_cache(cache_path)
    tag = "" if a.backend == "hf" else f"vllm|{a.max_new}|"  # hf keys unchanged; answers of the two backends never mix
    key = lambda p: hashlib.sha256(f"{tag}{a.adapter}|{a.temp}|{a.top_p}|{a.samples}|{a.sample_seed}|{p}".encode()).hexdigest()  # noqa: E731
    answers = collections.defaultdict(list)  # item index -> list of the 25 generations
    with open(cache_path, "a", encoding="utf-8") as cf:
        for oi, order in enumerate(orders):
            prompts = all_prompts[oi]
            todo = [i for i, p in enumerate(prompts) if key(p) not in cache]
            t1 = time.time()
            if a.backend == "vllm" and todo:
                part = list(dict.fromkeys(prompts[i] for i in todo))
                for p, outs in VS.sample(llm, part, [ids[p] for p in part], a.samples, a.temp, a.top_p, a.max_new, a.sample_seed + 1000 * oi, gen_cfg, stop_ids=stop,
                                         block=a.vllm_block, label=f"order {oi + 1}/{len(orders)}", stats=stats):
                    cache[key(p)] = outs
                    cf.write(json.dumps({"key": key(p), "outputs": outs}, ensure_ascii=False) + "\n")
                    cf.flush()
                todo = []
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
           "orders": a.orders, "samples": a.samples, "temp": a.temp, "vote_min": vote_min, "model": a.model, "profile": a.profile, "adapter": a.adapter, "timing": timing, "backend": a.backend, "max_new": a.max_new, "sampler_stats": stats,
           "seconds_per_text_all_views": round(total / max(1, len(items)), 3)}
    json.dump(rep, open(Path(a.out).with_suffix(".report.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
