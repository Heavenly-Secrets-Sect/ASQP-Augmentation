"""vLLM backend of the 25-view labellers (src/llm_views.py and llm/ft_views.py, --backend vllm).

The sampling distribution must be the one of the Hugging Face path (`model.generate(do_sample=True, temperature, top_p)`), so:
  * generate() silently adds the model's generation_config (Qwen2.5-32B/7B: top_k 20, repetition_penalty 1.05); vLLM's LLM.generate() does not.
    `defaults()` reads them from the model folder and `sample()` passes them on. Without this the views come from another distribution.
  * the prompts are tokenized by the caller exactly as for the HF path and handed over as token ids (no second chat template, no extra BOS);
  * weights in bf16, answers decoded without special tokens, the same stop tokens and length cap.
Not equal: the random numbers (each prompt has its own seed here, a batch shares one there), so single answers differ; votes are compared in scripts/compare_views.py.
"""
import hashlib
import json
import time
from pathlib import Path


def defaults(model_dir, may_be_missing=False):
    """top_k, repetition_penalty and stop ids that HF generate() takes from <model_dir>/generation_config.json. A model that has no such file (Qwen3.5-9B,
    may_be_missing) gets the values HF generate() falls back to: top_k 50, repetition_penalty 1.0; the caller gives the stop ids."""
    f = Path(model_dir) / "generation_config.json"
    if not f.exists() and may_be_missing:
        return {"top_k": 50, "repetition_penalty": 1.0, "eos": []}
    if not f.exists():
        raise SystemExit(f"{f} is missing: the HF path samples with its top_k / repetition_penalty, so vLLM must read it too")
    g = json.load(open(f))
    eos = g.get("eos_token_id")
    return {"top_k": g.get("top_k", 50), "repetition_penalty": g.get("repetition_penalty", 1.0), "eos": eos if isinstance(eos, list) else [eos]}


def read_cache(path):
    """{key: outputs}. A run killed while writing leaves half a line at the end: it is cut off, so that the file can be appended to."""
    cache, good = {}, 0
    if not Path(path).exists():
        return cache
    raw = open(path, "rb").read()
    for line in raw.splitlines(keepends=True):
        try:
            if not line.endswith(b"\n"):
                raise ValueError
            r = json.loads(line)
        except ValueError:
            if good + len(line) != len(raw):
                raise SystemExit(f"{path}: broken line in the middle of the cache")
            print(f"{path}: unfinished last line removed", flush=True)
            with open(path, "r+b") as f:
                f.truncate(good)
            break
        cache[r["key"]] = r["outputs"]
        good += len(line)
    return cache


def load(model_dir, max_len, gpu_util=0.92, max_num_seqs=256, prefix_caching=True, **kw):
    from vllm import LLM
    return LLM(model=str(model_dir), dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=gpu_util, max_num_seqs=max_num_seqs,
               enable_prefix_caching=prefix_caching, **kw)


def sample(llm, prompts, ids, n, temp, top_p, max_new, seed, gen, stop_ids=None, block=256, label="", stats=None):
    """Yields (prompt, [n answers]) block by block, so that the caller can save after every block. `prompts` are unique strings, `ids` their token ids.
    Prompts of one block share most of their prefix (instructions + shots), which vLLM computes once."""
    from vllm import SamplingParams
    stats = stats if stats is not None else {}
    order = sorted(range(len(prompts)), key=lambda i: len(ids[i]), reverse=True)
    t0 = time.time()
    for s in range(0, len(order), block):
        part = order[s:s + block]
        params = [SamplingParams(n=n, temperature=temp, top_p=top_p, top_k=gen["top_k"], repetition_penalty=gen["repetition_penalty"], max_tokens=max_new,
                                 seed=int(hashlib.sha256(f"{seed}|{prompts[i]}".encode()).hexdigest()[:7], 16), stop_token_ids=list(stop_ids or gen["eos"]),
                                 skip_special_tokens=True) for i in part]
        res = llm.generate([{"prompt_token_ids": ids[i]} for i in part], params, use_tqdm=False)
        for i, r in zip(part, res):
            outs = sorted(r.outputs, key=lambda o: o.index)
            assert len(outs) == n, f"{len(outs)} answers instead of {n}"
            stats["answers"] = stats.get("answers", 0) + n
            stats["out_tokens"] = stats.get("out_tokens", 0) + sum(len(o.token_ids) for o in outs)
            stats["cut_answers"] = stats.get("cut_answers", 0) + sum(o.finish_reason == "length" for o in outs)
            yield prompts[i], [o.text for o in outs]
        print(f"views {label}: {min(s + block, len(order))}/{len(order)} prompts, {time.time() - t0:.0f}s, {stats['cut_answers']} answers cut at {max_new} tokens so far", flush=True)
