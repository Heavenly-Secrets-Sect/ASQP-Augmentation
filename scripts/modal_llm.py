"""LLM jobs on Modal, one GPU per job: Qwen3.5-9B as labeller and student (q35_smoke, ft_*, s35_*) and the code-versus-text ablation (ct_*). Jobs: experiments/modal_llm.json.

    export ASQP_COMMIT=<sha>                                              # the code and data that run: a commit, never the working tree
    python3 -m modal run scripts/modal_llm.py::download                   # once: Qwen3.5-9B -> volume asqp-models (CPU only)
    read -s HF_TOKEN; export HF_TOKEN                                     # only for Gemma (gated): a token of an account that accepted its licence, kept out of files and history
    python3 -m modal run scripts/modal_llm.py::download --names gemma7b
    export ASQP_GPU=H100                                                  # or RTX-PRO-6000 (default), A100-80GB
    python3 -m modal run --detach scripts/modal_llm.py::launch --tag vm_smoke_h100 --jobs q35_smoke --max-usd 1.5      # one GPU type at a time: they share the merged folder
    python3 -m modal run --detach scripts/modal_llm.py::launch --tag vm --jobs ft_rest,ft_laptop --max-usd 25
    python3 -m modal run scripts/modal_run.py::status --tag vm            # shared with the T4 runner, same volume layout
    python3 -m modal run scripts/modal_run.py::fetch --tag vm             # -> runs_inbox/results_vm.zip, then kaggle_queue.py ingest

--max-usd is split over the jobs: a job is stopped when its GPU time would cost more than its share, also across restarts after a preemption (the
seconds used are kept on the volume). Outputs are written straight to the volume, and the answer cache after every block, so a stopped, preempted or
failed job continues where it was when it is launched again with the same --tag. Set the workspace spend limit in the Modal dashboard as the outer cap.
"""
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/repo_src")
COMMIT = os.environ.get("ASQP_COMMIT", "")
USD_H = {"RTX-PRO-6000": 3.39, "H100": 4.29, "A100-80GB": 2.69}  # price list of 2026-12-27
GPU = os.environ.get("ASQP_GPU", "RTX-PRO-6000")  # read on this machine; the container only runs the function it was made for
USD_PER_S = (USD_H[GPU] + 4 * 0.0473 + 32 * 0.008) / 3600  # GPU + 4 cores + 32 GiB
MODELS = {"qwen35_9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
          "qwen32b": ("Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"),
          "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
          "gemma7b": ("google/gemma-7b", "ff6768d9368919a1f025a54f9f5aa0ee591730bb")}
NEEDED = ["src", "llm/inlg.py", "llm/ft_views.py", "llm/locks", "scripts/compare_ft.py", "experiments/modal_llm.json", "data"]  # data: only the files listed in modal_llm.json, see _tree

app = modal.App("asqp-llm-label")
runs = modal.Volume.from_name("asqp-runs", create_if_missing=True)
models = modal.Volume.from_name("asqp-models", create_if_missing=True)


def _spec():
    return json.loads(subprocess.run(["git", "show", f"{COMMIT}:experiments/modal_llm.json"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def _tree():
    """The files the jobs read, at COMMIT, in a temporary folder."""
    sha = subprocess.run(["git", "rev-parse", COMMIT], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dest = Path(tempfile.gettempdir()) / f"asqp_llm_tree_{sha[:12]}"
    if not dest.exists():
        tmp = Path(tempfile.mkdtemp(dir=dest.parent))
        paths = [p for p in NEEDED if p != "data"] + _spec()["data"]
        tar = subprocess.run(["git", "archive", sha, "--", *paths], cwd=ROOT, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=tar, check=True)
        (tmp / "COMMIT").write_text(sha)
        tmp.rename(dest)
    return dest


ENV = {"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "ASQP_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "UNSLOTH_DISABLE_STATISTICS": "1",
       "KM_QWEN35": "/models/qwen35_9b", "KM_QWEN32B": "/models/qwen32b", "KM_QWEN7B": "/models/qwen7b", "KM_GEMMA7B": "/models/gemma7b"}
base = modal.Image.debian_slim(python_version="3.12")
images = {k: base for k in ("vllm", "unsloth", "q35")}
if modal.is_local():
    images = {k: base.uv_pip_install(requirements=[str(ROOT / f"llm/locks/modal-{k}.txt")], extra_options="--no-deps").env(ENV) for k in images}
    if COMMIT:
        images = {k: im.add_local_dir(_tree(), "/repo_src") for k, im in images.items()}


@app.function(image=base.pip_install("huggingface_hub[hf_xet]"), volumes={"/models": models}, timeout=2 * 3600, cpu=4, memory=8192,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])  # empty = anonymous (Qwen)
def fetch_model(name: str):
    from huggingface_hub import snapshot_download
    repo, rev = MODELS[name]
    snapshot_download(repo, revision=rev, local_dir=f"/models/{name}", allow_patterns=["*.safetensors", "*.json", "merges.txt", "tokenizer.model"])
    models.commit()
    return subprocess.run(["du", "-sh", f"/models/{name}"], capture_output=True, text=True).stdout


def _step(job, k, tag, max_s):
    """Step k of a job. Work folder = the repo files with outputs/ on the volume."""
    models.reload()
    runs.reload()
    vol = Path("/runs") / tag / "outputs"
    work = Path(tempfile.mkdtemp()) / "repo"
    subprocess.run(["cp", "-r", "/repo_src", str(work)], check=True)
    for d in ("_logs", "_job_times", "_clock"):
        (vol / d).mkdir(parents=True, exist_ok=True)
    (work / "outputs").symlink_to(vol)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", job["id"])
    clock = vol / "_clock" / name
    used = float(clock.read_text()) if clock.exists() else 0.0
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    with open(vol / "_logs" / f"{name}.log", "a") as log:
        log.write(f"[modal] {job['id']} step {k + 1}/{len(job['steps'])} on {gpu}, commit {(work / 'COMMIT').read_text()}, {used:.0f}s of {max_s:.0f}s used\n")
        log.flush()
        p = subprocess.Popen(["bash", "-c", job["steps"][k]["command"]], cwd=work, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rc = None
        while rc is None:
            try:
                rc = p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                clock.write_text(str(used + time.time() - t0))
                if used + time.time() - t0 > max_s:
                    os.killpg(p.pid, 9)
                    p.wait()
                    rc = 124
                    log.write(f"[modal] stopped: the job used its share of --max-usd ({max_s:.0f}s); launch it again with the same --tag to continue\n")
    used += time.time() - t0
    clock.write_text(str(used))
    runs.commit()
    models.commit()
    return {"rc": rc, "seconds": used, "gpu": gpu}


GPU_ARGS = dict(gpu=GPU, cpu=4, memory=32768, timeout=24 * 3600, volumes={"/runs": runs, "/models": models})


@app.function(image=images["vllm"], **GPU_ARGS)
def step_vllm(job: dict, k: int, tag: str, max_s: float):
    return _step(job, k, tag, max_s)


@app.function(image=images["unsloth"], **GPU_ARGS)
def step_unsloth(job: dict, k: int, tag: str, max_s: float):
    return _step(job, k, tag, max_s)


@app.function(image=images["q35"], **GPU_ARGS)
def step_q35(job: dict, k: int, tag: str, max_s: float):
    return _step(job, k, tag, max_s)


@app.function(image=base, volumes={"/runs": runs}, timeout=24 * 3600, cpu=0.125, memory=256, nonpreemptible=True)  # a restart here would start a step twice
def run_job(job: dict, tag: str, max_s: float):
    """The steps of one job, each in its own image; the next one starts only after a success."""
    for k, s in enumerate(job["steps"]):
        r = {"vllm": step_vllm, "unsloth": step_unsloth, "q35": step_q35}[s["image"]].remote(job, k, tag, max_s)
        if r["rc"]:
            break
    runs.reload()
    d = Path("/runs") / tag / "outputs/_job_times"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job['id']}.tsv").write_text(f"{job['id']}\t{r['seconds'] / 60:.1f}\t{r['rc']}\t{tag}\n")
    runs.commit()
    return {"job": job["id"], "rc": r["rc"], "minutes": round(r["seconds"] / 60, 1), "gpu": r["gpu"], "usd": round(r["seconds"] * job["usd_per_s"], 2)}


@app.local_entrypoint()
def download(names: str = "qwen35_9b"):
    for n, out in zip(names.split(","), fetch_model.map(names.split(","))):
        print(n, out)


@app.local_entrypoint()
def launch(tag: str, jobs: str, max_usd: float):
    if not COMMIT:
        raise SystemExit("set ASQP_COMMIT to the commit whose code and data the jobs run on")
    spec = _spec()["jobs"]
    ids = jobs.split(",")
    if [i for i in ids if i not in spec]:
        raise SystemExit(f"unknown job; experiments/modal_llm.json has {', '.join(spec)}")
    max_s = max_usd / len(ids) / USD_PER_S
    calls = [run_job.spawn({"id": i, "usd_per_s": USD_PER_S, **spec[i]}, tag, max_s) for i in ids]
    meta = {"tag": tag, "commit": subprocess.run(["git", "rev-parse", COMMIT], cwd=ROOT, capture_output=True, text=True).stdout.strip(), "round": "modal_llm", "session": tag,
            "jobs": ids, "gpus": [f"Modal {GPU}"], "calls": [c.object_id for c in calls], "max_usd": max_usd, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    f = Path(tempfile.mkdtemp()) / "session.json"
    f.write_text(json.dumps(meta, indent=1))
    with runs.batch_upload(force=True) as up:
        up.put_file(f, f"/{tag}/outputs/_sessions/{tag}/session.json")
    print(f"{len(ids)} job(s) on {GPU}, each stopped after {max_s / 3600:.1f} h of GPU time (${max_usd:.2f} in all) -> volume asqp-runs/{tag}")
    for i, c in zip(ids, calls):
        print(f"  {i}: {c.object_id}")
