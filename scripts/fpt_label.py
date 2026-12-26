"""Labels the three pools with an LLM of the FPT AI Marketplace: one pass (arm q4) and 25 views (arm q4v) of
experiments/PREREG_study1_amendment_2026-12-26.md. Run by .github/workflows/fpt-label.yml; needs FPT_API_KEY and no package.

    python3 scripts/fpt_label.py smoke --out outputs/ls_fpt_smoke          a few calls per dataset
    python3 scripts/fpt_label.py full  --out outputs/ls_fpt --minutes 165  the pools; stops after --minutes, the same command continues from the cache

    python3 scripts/fpt_label.py full --task rewrite --out outputs/qr_fpt  the second pool of experiments/PREREG_qr_second_generator_2026-12-27.md:
                                                                           the training reviews rewritten by the same model (src/aug/synth_reviews.py)

The datasets run side by side and share one request rate.
Exit 0: complete (prints DONE) or time is up. Exit 1: something needs a look.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL, CAP = "Qwen4-35B-A3B", "2048"
POOL = {"vi": ("data/aug/st_pool_train.jsonl", 45), "rest": ("data/aug/acos_rest_pool_train.jsonl", 33),
        "laptop": ("data/aug/acos_laptop_pool_train.jsonl", 57)}  # requests in flight at most
MAX_RPM = 90  # per key, of all datasets together; src/fpt_api.py (Rate) goes below it when the server lowers the limit of the key and back up when it can
TIME_UP, TRANSIENT = 4, 5  # exit codes of src/fpt_api.py


REWRITE = {"vi": ["--n", "20000", "--max_words", "80"],  # settings of data/aug/{syn,acos_rest,acos_laptop}_infill.report.json
           **{d: ["--n", n, "--max_words", "110", "--lang", "en", "--domain", dom, *(v for s in ("train", "dev", "test") for v in (f"--{s}_path", f"data/acos/{d}/{s}.jsonl"))]
              for d, n, dom in (("rest", "14300", "restaurant"), ("laptop", "27500", "laptop"))}}


def commands(d, out, smoke, task="label"):
    if task == "rewrite":
        return [(f"{out}/{d}_infill", [sys.executable, "-u", "src/aug/synth_reviews.py", "--mode", "infill", "--out", f"{out}/{d}_infill.jsonl", *REWRITE[d],
                                       "--llm_backend", "fpt", "--llm_model", MODEL, "--llm_temperature", "1.0", "--rpm", str(MAX_RPM), "--llm_workers", "16", "--latin_only",
                                       *(["--max_calls", os.environ.get("SMOKE_CALLS", "2")] if smoke else [])])]
    pool, workers = POOL[d]
    api = ["--backend", "fpt", "--fpt_model", MODEL, "--rpm", str(MAX_RPM), "--workers", str(workers), "--shots", "10", "--shot_seed", "42",
           "--per_call", "10", "--hf_max_new", CAP]
    one = [sys.executable, "-u", "src/llm_asqp.py", "label", "--dataset", d, "--in", pool, "--out", f"{out}/{d}_q4.jsonl", *api]
    views = [sys.executable, "-u", "src/llm_views.py", "label", "--dataset", d, "--in", pool, "--out", f"{out}/{d}_q4v.jsonl", *api,
             "--orders", "5", "--samples", "5", "--temp", "0.7", "--top_p", "1.0"]
    return [(f"{out}/{d}_q4", one + (["--max_calls", "2"] if smoke else [])), (f"{out}/{d}_q4v", views + (["--limit", "10"] if smoke else []))]


def work(d, out, smoke, state, task="label"):
    for stem, cmd in commands(d, out, smoke, task):
        report = ROOT / f"{stem}.report.json"  # the last file both scripts write
        for _ in range(1 if smoke else 10):
            if report.exists():
                break
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(f"[{Path(stem).name}] {line.rstrip()[:600]}", flush=True)
            code = p.wait()
            if code == TIME_UP:
                state[d] = "time is up"
                return
            if code not in (0, TRANSIENT):
                state[d] = f"{Path(stem).name}: exit {code}"
                return
            if code == TRANSIENT and not smoke:
                time.sleep(max(0, min(300, float(os.environ["FPT_DEADLINE"]) - time.time())))
        if not report.exists():
            state[d] = f"{Path(stem).name}: failed repeatedly"
            return
    state[d] = "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["smoke", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["label", "rewrite"], default="label")
    ap.add_argument("--minutes", type=float, default=165)
    a = ap.parse_args()
    os.environ["FPT_DEADLINE"] = str(time.time() + 60 * a.minutes)
    (ROOT / a.out).mkdir(parents=True, exist_ok=True)
    state = {}
    threads = [threading.Thread(target=work, args=(d, a.out, a.mode == "smoke", state, a.task)) for d in POOL]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("STATE", state, flush=True)
    if all(state.get(d) == "done" for d in POOL):
        print("DONE", flush=True)
    sys.exit(0 if all(state.get(d) in ("done", "time is up") for d in POOL) else 1)


if __name__ == "__main__":
    main()
