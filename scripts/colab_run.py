"""Run jobs of a released Kaggle session on a Google Colab T4 with the official Colab CLI (google-colab-cli), as a
third backend next to Kaggle and Modal. One Colab runtime per job, run one after another; the repo is fetched at the
release commit, torch is Colab's own, transformers is pinned to the version the Kaggle runs recorded.

    uv tool install google-colab-cli; colab new --gpu T4; colab stop     # once: browser login on this machine
    python3 scripts/colab_run.py --commit 0a5d3d7 --session 5 --jobs vt_vi_v5:s7 [--dry]
    python3 -m ... ingest: the zip lands in runs_inbox/results_<tag>.zip -> python3 scripts/kaggle_queue.py ingest

The jobs come from experiments/run_plan.json of that commit. Withdraw the Kaggle session first (or pass --jobs that
Kaggle does not run), or the same seed runs twice. Colab free tier: no published quota, sessions up to ~12 h and
reclaimed when idle or overused, so prefer short jobs (ACOS Rest / Laptop); a job cut short leaves no zip.
The zip has the layout of a Kaggle session zip (outputs/<run>/seed_<s>/ without checkpoint, outputs/_logs/<job>.log,
outputs/_job_times/<tag>.tsv, outputs/_sessions/<tag>/session.json).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Heavenly-Secrets-Sect/ASQP-Augmentation"
PINS = "transformers==4.57.6 sentencepiece protobuf pyvi"

REMOTE = r'''
import json, os, re, shutil, subprocess, sys, time, zipfile
job, sha, tag = json.loads(os.environ["JOB"]), os.environ["SHA"], os.environ["TAG"]
work = "/content/repo"
shutil.rmtree(work, ignore_errors=True)
for cmd in [f"git init -q {work}", f"git -C {work} remote add origin {os.environ['REPO']}.git",
            f"git -C {work} fetch -q --depth 1 origin {sha}", f"git -C {work} checkout -q FETCH_HEAD",
            f"pip install -q {os.environ['PINS']}"]:
    print("$", cmd, flush=True)
    if subprocess.call(cmd, shell=True):
        sys.exit(f"setup failed: {cmd}")
gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print(f"[colab] {job['id']} on {gpu}, commit {sha}", flush=True)
safe = re.sub(r"[^A-Za-z0-9_.-]", "_", job["id"])
os.makedirs(f"{work}/outputs/_logs", exist_ok=True)
t0 = time.time()
with open(f"{work}/outputs/_logs/{safe}.log", "w") as lf:
    p = subprocess.Popen(job["command"], shell=True, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = 0
    for line in p.stdout:
        lf.write(line)
        if time.time() - last > 20 or "done:" in line or "Error" in line:  # keep the CLI's idle timer alive without flooding
            print(line, end="", flush=True); last = time.time()
    rc = p.wait()
mins = (time.time() - t0) / 60
os.makedirs(f"{work}/outputs/_job_times", exist_ok=True)
open(f"{work}/outputs/_job_times/{tag}.tsv", "a").write(f"{job['id']}\t{mins:.1f}\t{rc}\t{tag}\n")
os.makedirs(f"{work}/outputs/_sessions/{tag}", exist_ok=True)
json.dump({"tag": tag, "commit": sha, "jobs": [job["id"]], "gpus": [f"Colab {gpu}"], "minutes": round(mins, 1)},
          open(f"{work}/outputs/_sessions/{tag}/session.json", "w"), indent=1)
with zipfile.ZipFile(f"/content/results_{tag}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for rel in job["outputs"] + [f"outputs/_logs/{safe}.log", f"outputs/_job_times/{tag}.tsv", f"outputs/_sessions/{tag}"]:
        src = os.path.join(work, rel)
        paths = [src] if os.path.isfile(src) else [os.path.join(d, f) for d, _, fs in os.walk(src) for f in fs]
        for q in paths:
            if "checkpoint" not in os.path.relpath(q, work).split(os.sep):
                z.write(q, os.path.relpath(q, work))
open(f"/content/done_{tag}.txt", "w").write(str(rc))  # polled by the wrapper if the websocket drops
print(f"[colab] {job['id']} rc={rc} after {mins:.1f} min; zip ready", flush=True)
sys.exit(rc)
'''


def colab(*args, check=True):
    print("+ colab", " ".join(a if not a.startswith("JOB=") else "JOB=<job json>" for a in args), flush=True)
    return subprocess.run(["colab", *args], check=check)


def assign(name, gpu, tries=12, wait_s=300):
    """colab new does not wait for a free GPU (412 / 400 / exhausted 5xx exit 1 at once): retry with a pause."""
    for i in range(tries):
        if colab("new", "-s", name, "--gpu", gpu, check=False).returncode == 0:
            return True
        print(f"no {gpu} runtime ({i + 1}/{tries}); retry in {wait_s // 60} min", flush=True)
        time.sleep(wait_s)
    return False


def fetch(name, remote, local):
    """Contents API download (does not go through the busy kernel); False if the file is not there yet."""
    return subprocess.run(["colab", "download", "-s", name, remote, str(local)], capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True, help="release commit whose run_plan.json holds the jobs")
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--jobs", default="", help="comma-separated job ids of that session (default: all)")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", a.commit], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    plan = json.loads(subprocess.run(["git", "show", f"{sha}:experiments/run_plan.json"], cwd=ROOT, capture_output=True,
                                     text=True, check=True).stdout)
    sess = next(s for s in plan["sessions"] if s["session"] == a.session)
    ids = [j for j in sess["jobs"] if not a.jobs or j in a.jobs.split(",")]
    print(f"{plan['round']} s{a.session} at {sha[:7]}: {len(ids)} job(s) on Colab {a.gpu}: {', '.join(ids)}")
    if a.dry:
        return
    remote = Path(tempfile.mkdtemp()) / "colab_job.py"
    remote.write_text(REMOTE)
    for jid in ids:
        job = plan["jobs"][jid]
        tag = f"{plan['round']}_s{a.session}_colab_{re.sub(r'[^A-Za-z0-9]', '', jid.split(':')[-1])}_{jid.split(':')[0][-12:]}"
        name = f"asqp-{int(time.time())}"  # unique: colab new overwrites a session record with the same name
        if not assign(name, a.gpu):
            print(f"{jid}: no {a.gpu} runtime after retries; skipped")
            continue
        out = ROOT / f"runs_inbox/results_{tag}.zip"
        out.parent.mkdir(exist_ok=True)
        marker = Path(tempfile.mkdtemp()) / "done.txt"
        try:
            env = [f"JOB={json.dumps(job)}", f"SHA={sha}", f"TAG={tag}", f"REPO={REPO}", f"PINS={PINS}"]
            rc = colab("exec", "-s", name, "-f", str(remote), "--timeout", "1800",
                       *sum([["--env", e] for e in env], []), check=False).returncode
            # exit 1 can also mean the websocket dropped or went silent while the job keeps running remotely
            # (the kernel is never interrupted): poll the done marker before giving up on the runtime.
            while not fetch(name, f"/content/done_{tag}.txt", marker):
                if subprocess.run(["colab", "status", "-s", name], capture_output=True).returncode != 0:
                    print(f"{jid}: runtime gone before the job finished (exec rc {rc})"); break
                print(f"{jid}: exec returned {rc}, job still running remotely; next check in 5 min", flush=True)
                time.sleep(300)
            if marker.exists() and fetch(name, f"/content/results_{tag}.zip", out):
                print(f"{jid}: job rc {marker.read_text()}; {out} ({out.stat().st_size / 1e6:.1f} MB); "
                      "next: python3 scripts/kaggle_queue.py ingest")
        finally:
            colab("stop", "-s", name, check=False)


if __name__ == "__main__":
    main()
