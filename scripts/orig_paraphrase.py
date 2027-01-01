"""The released Paraphrase code (github.com/IsakZhang/ABSA-QUAD, commit below) on ACOS, with and without the augmented data.
Registered in experiments/PREREG_orig_paraphrase_2026-12-31.md. The repository has no licence, so no line of it is kept here: it is cloned at run time
and only the edits listed in EDITS are applied (each must match exactly once). Settings are those of its run.sh: t5-base, 20 epochs, batch 16,
learning rate 3e-4, no use of the development set, last state, greedy decoding, 128 tokens for input and target.

    python scripts/orig_paraphrase.py prepare --code DIR --dataset rest --arm none [--limit 64]   # edits + data files; --limit: smoke, 'test' = first dev reviews
    python scripts/orig_paraphrase.py collect --code DIR --dataset rest --arm none --seed 42 --out outputs/op_rest_none/seed_42
"""
import argparse
import json
import subprocess
from pathlib import Path

SHA = "ce4d4a51fc5b1abf67a315e8d15296880af3c326"
EDITS = {
    "data_utils.py": [("def read_line_examples_from_file(data_path, silence):", "def read_line_examples_from_file(data_path, silence=True):")],  # the callers pass one argument
    "main.py": [
        ("args = init_args()\n", "args = init_args()\nseed_everything(args.seed)\n"),  # imported and given as an option, but never called
        ("    # pickle.dump(results, open(f\"{args.output_dir}/results-{args.dataset}.pickle\", 'wb'))",
         "    pickle.dump({**results, 'outputs': outputs}, open(f\"{args.output_dir}/results-{args.dataset}.pickle\", 'wb'))"),  # keep the predictions
    ],
}
ROOT = Path(__file__).resolve().parents[1]
AUG = {"none": lambda d: [], "prop": lambda d: [f"data/aug/cv_{d}_vote.jsonl", f"data/aug/acos_{d}_ada_joint.jsonl"],  # the training data of the proposed method
       "propt": lambda d: AUG["prop"](d),  # the same data with the quads of every training target in text order, as in the proposed method
       "copy": lambda d: [f"data/aug/cp_{d}_copy.jsonl"]}  # the size-matched Copy control of the main study


def rows(p):
    return [json.loads(x) for x in open(ROOT / p, encoding="utf-8") if x.strip()]


def cat(c):
    return c.lower().replace("#", " ")


def line(x):
    """One review in the released format: words####[[aspect, category, polarity, opinion], ...]; implicit spans are NULL."""
    n = lambda s: "NULL" if s.lower() == "null" else s
    assert "####" not in x["text"] and "\n" not in x["text"] and x["quads"], x["id"]
    return x["text"] + "####" + repr([[n(q["aspect"]), cat(q["category"]), q["polarity"], n(q["opinion"])] for q in x["quads"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "collect"])
    ap.add_argument("--code", required=True); ap.add_argument("--dataset", choices=["rest", "laptop"], required=True); ap.add_argument("--arm", choices=list(AUG), required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args(); code = Path(a.code); name = f"acos_{a.dataset}_{a.arm}"
    test = rows(f"data/acos/{a.dataset}/{'dev' if a.limit else 'test'}.jsonl")[: 32 if a.limit else None]
    if a.step == "prepare":
        assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True).stdout.strip() == SHA
        for f, edits in EDITS.items():
            t = (code / f).read_text(encoding="utf-8")
            for old, new in edits:
                if new not in t:
                    assert t.count(old) == 1, (f, old, t.count(old))
                    t = t.replace(old, new)
            (code / f).write_text(t, encoding="utf-8")
        train = rows(f"data/acos/{a.dataset}/train.jsonl") + [x for p in AUG[a.arm](a.dataset) for x in rows(p)]
        if a.arm == "propt":
            import sys
            sys.path.insert(0, str(ROOT / "src"))
            from asqp_common import text_order
            n = sum(text_order(x["text"], x["quads"]) != x["quads"] for x in train)
            train = [{**x, "quads": text_order(x["text"], x["quads"])} for x in train]
            print("targets reordered:", n)
        d = code / "data" / name; d.mkdir(parents=True, exist_ok=True)
        for sp, xs in (("train", train[: a.limit or None]), ("dev", rows(f"data/acos/{a.dataset}/dev.jsonl")), ("test", test)):
            (d / f"{sp}.txt").write_text("".join(line(x) + "\n" for x in xs), encoding="utf-8")
        print(name, "train", len(train[: a.limit or None]), "test", len(test))
        return
    import pickle
    r = pickle.load(open(code / f"outputs/{name}/results-{name}.pickle", "rb"))
    assert len(r["outputs"]) == len(test)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    n = lambda s: s.lower() if s.lower() == "null" else s
    pol = {"great": "positive", "bad": "negative", "ok": "neutral"}  # the released parser leaves the word of the template
    with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for x, o, p in zip(test, r["outputs"], r["preds"]):  # preds: (category, aspect, polarity, opinion) as parsed by the released code
            f.write(json.dumps({"id": x["id"], "gold": [[cat(q["category"]), q["aspect"], q["opinion"], q["polarity"]] for q in x["quads"]],
                                "pred": [[c, n(at), n(ot), pol.get(s, s)] for c, at, s, ot in p], "output": o}, ensure_ascii=False) + "\n")
    import platform
    from importlib.metadata import version
    import torch
    json.dump({"code": SHA, "dataset": a.dataset, "arm": a.arm, "seed": a.seed, "limit": a.limit, "aug_path": AUG[a.arm](a.dataset), "n_train": sum(1 for _ in open(code / f"data/{name}/train.txt")),
               "released_scorer": r["scores"], "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "versions": {"python": platform.python_version(), "torch": torch.__version__, **{k: version(k) for k in ("transformers", "pytorch_lightning", "tokenizers", "sentencepiece")}}},
              open(out / "run_config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
