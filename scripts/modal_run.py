"""Run the jobs of a released Kaggle session on Modal when Kaggle has no free GPU (sessions queued for days).
One container per job on an NVIDIA T4 (the Kaggle GPU; precision as there), the repo at the release commit
(git archive), torch / transformers at the versions the Kaggle runs recorded. Outputs go to the volume asqp-runs.

    ASQP_COMMIT=1410d22 modal run --detach scripts/modal_run.py::launch --session 5 --tag ecv.2_s5m
    modal run scripts/modal_run.py::status --tag ecv.2_s5m
    modal run scripts/modal_run.py::fetch --tag ecv.2_s5m     # -> runs_inbox/results_<tag>.zip, then kaggle_queue.py ingest
    ASQP_COMMIT=<sha> modal run scripts/modal_run.py::smoke [--ec]   # 8 examples, about one cent

The jobs are those of the session in experiments/run_plan.json of that commit (--jobs picks a subset). The Kaggle
session must be withdrawn first (notebook deleted, bot session cancelled), or the same seed runs twice.
Gated models (vinai/phobert-base-v2) read HF_TOKEN from the Modal secret asqp-hf; ASQP_NO_SECRET=1 runs without it
(the Paraphrase students need no gated model). --session 0 takes the jobs of all sessions of the plan.
A job is stopped (exit code 124) after --max-factor times its estimate, so that a hanging job cannot spend on.
The zip has the layout of a Kaggle session zip: outputs/<run>/seed_<s>/ (no checkpoint), outputs/_logs/<job>.log,
outputs/_job_times/<tag>.tsv (job, minutes, exit code, tag) and outputs/_sessions/<tag>/session.json.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
COMMIT = os.environ.get("ASQP_COMMIT", "")
GPU = os.environ.get("ASQP_GPU", "T4")
NO_SECRET = os.environ.get("ASQP_NO_SECRET", "")
SECRETS = [] if NO_SECRET else [modal.Secret.from_name("asqp-hf")]
app = modal.App("asqp-runs")
runs = modal.Volume.from_name("asqp-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("asqp-hf-cache", create_if_missing=True)


def _checkout():
    """The repo tree at COMMIT, extracted once into a temporary folder (local side only)."""
    if not COMMIT:
        return None
    sha = subprocess.run(["git", "rev-parse", COMMIT], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dest = Path(tempfile.gettempdir()) / f"asqp_tree_{sha[:12]}"
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        archive = subprocess.Popen(["git", "archive", sha], cwd=ROOT, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(tmp)], stdin=archive.stdout, check=True)
        archive.wait()
        (tmp / "COMMIT").write_text(sha)
        tmp.rename(dest)
    return dest


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "transformers==4.57.6", "sentencepiece", "protobuf", "numpy", "pyvi")
         .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/hf", "ASQP_NO_SECRET": NO_SECRET}))
tree = _checkout() if modal.is_local() else None
if tree:
    image = image.add_local_dir(tree, "/repo_src")


def _run_job(job, tag):
    work = Path(tempfile.mkdtemp(prefix="repo_"))
    shutil.copytree("/repo_src", work, dirs_exist_ok=True)
    (work / "outputs/_logs").mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True,
                         text=True).stdout.strip()
    log = work / f"outputs/_logs/{re.sub(r'[^A-Za-z0-9_.-]', '_', job['id'])}.log"
    t0 = time.time()
    with open(log, "w") as lf:
        lf.write(f"[modal] {job['id']} on {gpu}, commit {(work / 'COMMIT').read_text()}\n")
        lf.flush()
        proc = subprocess.Popen(job["command"], shell=True, cwd=work, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=job["max_min"] * 60 if job.get("max_min") else None)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = 124
            lf.write(f"[modal] stopped after {job['max_min']} minutes\n")
    mins = (time.time() - t0) / 60
    dest = Path("/runs") / tag
    for rel in job["outputs"] + [str(log.relative_to(work))]:
        src = work / rel
        for p in ([src] if src.is_file() else sorted(src.rglob("*")) if src.exists() else []):
            if p.is_file() and "checkpoint" not in p.relative_to(work).parts:
                q = dest / p.relative_to(work)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
    tdir = dest / "outputs/_job_times"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', job['id'])}.tsv").write_text(f"{job['id']}\t{mins:.1f}\t{rc}\t{tag}\n")
    runs.commit()
    hf_cache.commit()
    return {"job": job["id"], "rc": rc, "minutes": round(mins, 1), "gpu": gpu}


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/runs": runs, "/hf": hf_cache},
              secrets=SECRETS)
def run_job(job: dict, tag: str):
    return _run_job(job, tag)


@app.function(image=image, gpu=GPU, timeout=1800, volumes={"/runs": runs, "/hf": hf_cache},
              secrets=SECRETS)
def smoke_job(command: str):
    return _run_job({"id": "smoke:s42", "outputs": ["outputs/_smoke/seed_42"], "command": command}, "_smoke")


def _plan():
    return json.loads(subprocess.run(["git", "show", f"{COMMIT}:experiments/run_plan.json"], cwd=ROOT,
                                     capture_output=True, text=True, check=True).stdout)


@app.local_entrypoint()
def smoke(ec: bool = False):
    cmd = ("python -u src/train_extract_classify.py --output_dir outputs/_smoke --seeds 42 --lang vi --limit 8 "
           "--epochs1 1 --epochs2 1" if ec else
           "python -u src/train_paraphrase.py --output_dir outputs/_smoke --seeds 42 --limit 8 --epochs 2")
    print(smoke_job.remote(cmd))


@app.local_entrypoint()
def launch(session: int, tag: str, jobs: str = "", max_factor: float = 2.1):
    plan = _plan()
    pool = [j for s in plan["sessions"] if session in (0, s["session"]) for j in s["jobs"]]
    want = [j for j in jobs.split(",") if j]
    if set(want) - set(pool):
        raise SystemExit(f"not in the plan: {sorted(set(want) - set(pool))}")
    ids = [j for j in pool if not want or j in want]
    print(f"{plan['round']} s{session} at {COMMIT}: {len(ids)} jobs on {GPU} -> volume asqp-runs/{tag}")
    calls = [run_job.spawn({**plan["jobs"][j], "max_min": round(plan["jobs"][j]["est_min"] * max_factor)}, tag)
             for j in ids]
    meta = {"tag": tag, "commit": subprocess.run(["git", "rev-parse", COMMIT], cwd=ROOT, capture_output=True,
                                                 text=True).stdout.strip(),
            "round": plan["round"], "session": session, "jobs": ids, "gpus": [f"Modal {GPU}"],
            "calls": [c.object_id for c in calls], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    sdir = Path(tempfile.mkdtemp()) / f"outputs/_sessions/{tag}"
    sdir.mkdir(parents=True)
    (sdir / "session.json").write_text(json.dumps(meta, indent=1))
    with runs.batch_upload(force=True) as up:
        up.put_file(sdir / "session.json", f"/{tag}/outputs/_sessions/{tag}/session.json")
    for j, c in zip(ids, calls):
        print(f"  {j}: {c.object_id}")


@app.local_entrypoint()
def status(tag: str):
    meta = json.loads(b"".join(runs.read_file(f"/{tag}/outputs/_sessions/{tag}/session.json")))
    for j, cid in zip(meta["jobs"], meta["calls"]):
        try:
            r = modal.FunctionCall.from_id(cid).get(timeout=0)
            print(f"{j:28s} done rc={r['rc']} {r['minutes']} min on {r['gpu']}")
        except TimeoutError:
            print(f"{j:28s} running or waiting")
        except Exception as e:
            print(f"{j:28s} FAILED {type(e).__name__}: {str(e)[:120]}")


@app.local_entrypoint()
def fetch(tag: str):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "asqp-runs", f"/{tag}", d], check=True)
        base = Path(d) / tag
        times = sorted((base / "outputs/_job_times").glob("*.tsv"))
        rows = "".join(t.read_text() for t in times)
        shutil.rmtree(base / "outputs/_job_times")
        (base / "outputs/_job_times").mkdir()
        (base / f"outputs/_job_times/{tag}.tsv").write_text(rows)
        out = ROOT / f"runs_inbox/results_{tag}.zip"
        out.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(base))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB); jobs finished: {rows.count(chr(10))}")
    print(rows, end="")
