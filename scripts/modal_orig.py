"""Runs scripts/orig_paraphrase.py on Modal (RTX PRO 6000). One container holds one dataset and arm and trains the given seeds side by side.

    export ASQP_COMMIT=<sha>
    python3 -m modal run scripts/modal_orig.py::smoke                                  # small train set, dev reviews as 'test', no score of the test set
    python3 -m modal run --detach scripts/modal_orig.py::launch --tag op_a --jobs rest_none:42+123+2024+7+99,rest_prop:42+123 --max-min 120
Outputs: volume asqp-runs/<tag>/outputs/op_<dataset>_<arm>/seed_<s>, in the layout of scripts/modal_run.py.
"""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/repo_src")
COMMIT = os.environ.get("ASQP_COMMIT", "")
SHA = "ce4d4a51fc5b1abf67a315e8d15296880af3c326"
T5 = ("google-t5/t5-base", "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1")
FILES = ["src/asqp_common.py", "scripts/orig_paraphrase.py", "scripts/orig_compat.py", "data/acos/rest", "data/acos/laptop", "data/aug/cv_rest_vote.jsonl", "data/aug/cv_laptop_vote.jsonl",
         "data/aug/acos_rest_ada_joint.jsonl", "data/aug/acos_laptop_ada_joint.jsonl", "data/aug/cp_rest_copy.jsonl", "data/aug/cp_laptop_copy.jsonl"]
app = modal.App("asqp-orig-paraphrase")
runs = modal.Volume.from_name("asqp-runs", create_if_missing=True)
PY = "/v39/bin/python"  # Python 3.9: the last one with a wheel of tokenizers 0.9.4; Modal itself needs a newer one
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git").pip_install("uv", "huggingface_hub")
         .run_commands("uv venv --python 3.9 --python-preference only-managed /v39",
                       f"uv pip install --python {PY} torch==2.8.0 transformers==4.0.0 pytorch_lightning==0.8.1 sentencepiece==0.1.96 numpy==1.23.5 protobuf==3.20.3 setuptools==69.5.1 tensorboard==2.11.2 six",
                       f"python -c \"from huggingface_hub import snapshot_download as d; d('{T5[0]}', revision='{T5[1]}', local_dir='/T5-base', allow_patterns=['config.json', 'pytorch_model.bin', 'spiece.model'])\"",
                       f"git clone -q https://github.com/IsakZhang/ABSA-QUAD.git /absa && cd /absa && git checkout -q {SHA}")
         .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}))
if modal.is_local() and COMMIT:
    sha = subprocess.run(["git", "rev-parse", COMMIT], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    tree = Path(tempfile.gettempdir()) / f"asqp_orig_{sha[:12]}"
    if not tree.exists():
        tmp = Path(tempfile.mkdtemp(dir=tree.parent))
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=subprocess.run(["git", "archive", sha, "--", *FILES], cwd=ROOT, capture_output=True, check=True).stdout, check=True)
        (tmp / "COMMIT").write_text(sha)
        tmp.rename(tree)
    image = image.add_local_dir(tree, "/repo_src")


@app.function(image=image, gpu="RTX-PRO-6000", cpu=4, memory=16384, timeout=8 * 3600, volumes={"/runs": runs})
def group(tag: str, name: str, seeds: list, max_min: float, limit: int = 0, epochs: int = 20):
    import shutil
    d, arm = name.split("_")
    dest = Path("/runs") / tag / "outputs"
    for sub in ("_logs", "_job_times"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    t0, procs, res = time.time(), {}, {}
    for s in seeds:
        code = f"/work/{name}_{s}"
        shutil.copytree("/absa", code)
        log = open(dest / f"_logs/op_{name}_{s}.log", "w")
        log.write(f"[modal] op_{name}_{s}, commit {Path('/repo_src/COMMIT').read_text()}, {len(seeds)} seeds side by side\n"); log.flush()
        base = f"--code {code} --dataset {d} --arm {arm}" + (f" --limit {limit}" if limit else "")
        cmd = (f"{PY} /repo_src/scripts/orig_paraphrase.py prepare {base} && cd {code} && {PY} /repo_src/scripts/orig_compat.py main.py --task asqp --dataset acos_{name} --model_name_or_path /T5-base --n_gpu 0 --do_train --do_direct_eval "
               f"--train_batch_size 16 --gradient_accumulation_steps 1 --eval_batch_size 16 --learning_rate 3e-4 --num_train_epochs {epochs} --seed {s} 2>&1 | tr '\\r' '\\n' | awk 'NR%200==1 || !/it\\/s/' && "
               f"{PY} /repo_src/scripts/orig_paraphrase.py collect {base} --seed {s} --out outputs/op_{name}/seed_{s}")
        procs[s] = (subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log)
    for s, (p, log) in procs.items():
        try:
            rc = p.wait(timeout=max(1, max_min * 60 - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9); rc = 124
        log.close(); m = (time.time() - t0) / 60; res[s] = (rc, round(m, 1))
        src = Path(f"/repo_src/outputs/op_{name}/seed_{s}")
        if rc == 0:
            shutil.copytree(src, dest / f"op_{name}/seed_{s}", dirs_exist_ok=True)
        (dest / f"_job_times/op_{name}_{s}.tsv").write_text(f"op_{name}:s{s}\t{m:.1f}\t{rc}\t{tag}\n")
        runs.commit()
    return {"job": name, "rc_minutes": res, "minutes": round((time.time() - t0) / 60, 1)}


@app.local_entrypoint()
def smoke(limit: int = 3200, seeds: str = "42", name: str = "rest_none"):
    s = [int(x) for x in seeds.split("+")]
    print(group.remote(f"_op_smoke_{len(s)}", name, s, 25, limit, 1))


@app.local_entrypoint()
def launch(tag: str, jobs: str, max_min: float):
    if not COMMIT:
        raise SystemExit("set ASQP_COMMIT")
    js = [(j.split(":")[0], [int(x) for x in j.split(":")[1].split("+")]) for j in jobs.split(",")]
    calls = [group.spawn(tag, n, s, max_min) for n, s in js]
    meta = {"tag": tag, "commit": sha, "round": "orig_paraphrase", "session": tag, "jobs": jobs.split(","), "gpus": ["Modal RTX-PRO-6000"], "calls": [c.object_id for c in calls], "max_min": max_min, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    f = Path(tempfile.mkdtemp()) / "session.json"; f.write_text(json.dumps(meta, indent=1))
    with runs.batch_upload(force=True) as up:
        up.put_file(f, f"/{tag}/outputs/_sessions/{tag}/session.json")
    print("\n".join(f"{j}: {c.object_id}" for j, c in zip(jobs.split(","), calls)))
