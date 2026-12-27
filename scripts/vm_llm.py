"""Jobs of experiments/modal_llm.json on one rented Linux machine with an NVIDIA GPU (e.g. an FPT GPU VM), one after another. Standard library only.

    git clone https://github.com/<repo>.git asqp && cd asqp && git checkout <sha>      # a commit, never edited files
    python3 scripts/vm_llm.py setup                                                   # uv, two environments from llm/locks, model weights
    nohup python3 scripts/vm_llm.py run --tag vm_ft --jobs q35_smoke,ft_rest,ft_check,ft_laptop,ft_vi --usd-h 3.49 --max-usd 40 > run.out 2>&1 &
    python3 scripts/vm_llm.py status --tag vm_ft

The steps of a job run in the environment named by their "image": q35 (training of Qwen3.5-9B) or vllm by default,
unsloth (Gemma-7B, Qwen2.5-7B; as scripts/modal_llm.py) with setup --envs unsloth. A finished job is skipped,
a stopped one continues from its last epoch or its answer cache when the same command is given again. After every step the results are packed into
results_<tag>.zip for runs_inbox/ (kaggle_queue.py ingest). A failed job stops the queue.
--max-usd counts from the start of the machine (uptime x --usd-h), because the provider bills from there. Reaching it stops the jobs, NOT the bill:
the machine has to be deleted by hand.
Gemma is gated: `setup --models gemma7b` reads HF_TOKEN from the environment and does not store it.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen35_9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 20),
          "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", 15),
          "gemma7b": ("google/gemma-7b", "ff6768d9368919a1f025a54f9f5aa0ee591730bb", 34)}  # name -> repository, revision (as in modal_llm.py), GB
ENV = {"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "ASQP_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "UNSLOTH_DISABLE_STATISTICS": "1",
       "KM_QWEN35": "/models/qwen35_9b", "KM_QWEN7B": "/models/qwen7b", "KM_GEMMA7B": "/models/gemma7b"}
ENVS = Path(os.environ.get("VM_ENVS", "/models/envs"))
MIN_DRIVER = 580  # CUDA 13.0, which the lock files need


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-c", cmd], check=True, **kw)


def out(cmd):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.strip()


def gpu():
    return out("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")


def uptime_h():
    f = Path("/proc/uptime")
    return float(f.read_text().split()[0]) / 3600 if f.exists() else 0.0


def cmd_setup(a):
    g = gpu()
    print("GPU:", g or "none", flush=True)
    if not g:
        sys.exit("no NVIDIA GPU or driver")
    if int(g.splitlines()[0].split(",")[1].strip().split(".")[0]) < MIN_DRIVER:
        sys.exit(f"driver {g.split(',')[1].strip()} is older than {MIN_DRIVER}: torch for CUDA 13.0 will not start; use another OS image")
    if not Path("/models").exists():
        big = a.disk or "/"
        sh(f"sudo mkdir -p {big}/models && sudo chown $(id -u):$(id -g) {big}/models" + ("" if big == "/" else f" && sudo ln -s {big}/models /models"))
    names = [m for m in a.models.split(",") if m]
    free = shutil.disk_usage("/models").free / 1e9
    if free < 60 + 2.2 * sum(MODELS[m][2] for m in names):
        sys.exit(f"only {free:.0f} GB free under /models; give a larger disk with --disk <mount point>")
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(uv).exists():
        sh("curl -LsSf https://astral.sh/uv/install.sh | sh")
    t0 = time.time()
    os.environ["UV_CACHE_DIR"] = "/models/uv_cache"
    envs = a.envs.split(",")

    def env(k):
        mod = "vllm" if k == "vllm" else "unsloth"
        py = ENVS / k / "bin/python"
        if not py.exists():
            sh(f"{uv} venv -q --python 3.12 {ENVS / k}")
        sh(f"{uv} pip install -q --no-deps --python {py} -r {ROOT}/llm/locks/modal-{k}.txt")
        sh(f"{py} -c \"import {mod}, torch; print('{k}', {mod}.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0), (torch.ones(8, device='cuda') @ torch.ones(8, device='cuda')).item())\"")
        if k == "q35":
            sh(f"{py} -c \"from transformers.utils.import_utils import is_flash_linear_attention_available as f; import fla; assert f(); print('flash-linear-attention', fla.__version__)\"")

    def model(m):
        repo, rev, _ = MODELS[m]
        code = (f"from huggingface_hub import snapshot_download as d; d('{repo}', revision='{rev}', local_dir='/models/{m}', "
                "allow_patterns=['*.safetensors', '*.json', 'merges.txt', 'tokenizer.model'])")
        sh(f"{uv} run -q --no-project --python 3.12 --with huggingface_hub==1.33.0 python -c \"{code}\"")
        sh(f"du -sh /models/{m}")

    with ThreadPoolExecutor(8) as ex:  # the machine is billed while it installs: environments and weights at the same time
        for f in [ex.submit(env, k) for k in envs] + [ex.submit(model, m) for m in names]:
            f.result()
    print(f"setup done in {(time.time() - t0) / 60:.1f} min; machine up for {uptime_h():.2f} h", flush=True)


PACKING = threading.Lock()


def pack(tag, wait=False):
    """results_<tag>.zip of outputs/, without the adapters (large, only needed on this machine). In the background, so that the GPU does not wait; the last call waits."""
    def work():
        with PACKING:
            _pack(tag)
    if wait:
        work()
    elif not PACKING.locked():
        threading.Thread(target=work).start()


def _pack(tag):
    zpath = ROOT / f"results_{tag}.zip"
    tmp = zpath.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for q in sorted((ROOT / "outputs").rglob("*")):
            if q.is_file() and "resume" not in q.parts and q.name != "adapter_model.safetensors":
                z.write(q, q.relative_to(ROOT))
    tmp.replace(zpath)
    print(f"[pack] {zpath.name} {zpath.stat().st_size / 1e6:.1f} MB", flush=True)


def cmd_run(a):
    spec = json.load(open(ROOT / "experiments/modal_llm.json"))["jobs"]
    ids = a.jobs.split(",")
    if [i for i in ids if i not in spec]:
        sys.exit(f"unknown job; experiments/modal_llm.json has {', '.join(spec)}")
    if out(f"git -C {ROOT} status --porcelain --untracked-files=no"):
        sys.exit("tracked files were changed: the jobs run only on a commit")
    O = ROOT / "outputs"
    for d in ("_logs", "_job_times", "_state", f"_sessions/{a.tag}"):
        (O / d).mkdir(parents=True, exist_ok=True)
    lock = O / "_state" / "running.pid"
    if lock.exists() and out(f"ps -p {lock.read_text()} -o args= | grep vm_llm"):
        sys.exit(f"already running (pid {lock.read_text()})")
    lock.write_text(str(os.getpid()))
    (O / "_state" / "queue.end").unlink(missing_ok=True)
    sess = O / f"_sessions/{a.tag}/session.json"
    info = json.load(open(sess)) if sess.exists() else {"tag": a.tag, "round": "modal_llm", "session": a.tag, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "starts": []}
    info.update(commit=out(f"git -C {ROOT} rev-parse HEAD"), jobs=ids, gpus=gpu().splitlines(), usd_h=a.usd_h, max_usd=a.max_usd)
    info["starts"].append(time.strftime("%Y-%m-%d %H:%M:%S"))
    sess.write_text(json.dumps(info, indent=1))
    print(f"{len(ids)} job(s) on {gpu()}, commit {info['commit'][:12]}; machine up {uptime_h():.2f} h = ${uptime_h() * a.usd_h:.2f} of ${a.max_usd:.2f}", flush=True)
    rc = 0
    for i in ids:
        done = O / "_state" / f"{i}.done"
        if done.exists():
            print(f"[{i}] done before", flush=True)
            continue
        clock = O / "_state" / f"{i}.seconds"
        used, rc = float(clock.read_text()) if clock.exists() else 0.0, 0
        for k, s in enumerate(spec[i]["steps"]):
            env = {**os.environ, **ENV, "PATH": f"{ENVS / s['image'] / 'bin'}:{os.environ['PATH']}"}
            env.pop("HF_TOKEN", None)
            t0 = time.time()
            print(f"[{i}] step {k + 1}/{len(spec[i]['steps'])} ({s['image']}) starts {time.strftime('%H:%M:%S')}", flush=True)
            with open(O / "_logs" / f"{i}.log", "a") as log:
                log.write(f"[vm] {i} step {k + 1} on {gpu()}, commit {info['commit']}, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log.flush()
                p = subprocess.Popen(["bash", "-c", s["command"]], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                rc = None
                while rc is None:
                    try:
                        rc = p.wait(timeout=a.poll)
                    except subprocess.TimeoutExpired:
                        clock.write_text(str(used + time.time() - t0))
                        if uptime_h() * a.usd_h >= a.max_usd:
                            os.killpg(p.pid, signal.SIGKILL)
                            p.wait()
                            rc = 124
            used += time.time() - t0
            clock.write_text(str(used))
            print(f"[{i}] step {k + 1} ended with code {rc} after {(time.time() - t0) / 60:.1f} min; machine so far ${uptime_h() * a.usd_h:.2f}", flush=True)
            if rc:
                break
            if k + 1 < len(spec[i]["steps"]):
                pack(a.tag)
        (O / "_job_times" / f"{a.tag}_{i}.tsv").write_text(f"{i}\t{used / 60:.1f}\t{rc}\t{a.tag}\n")
        if not rc:
            done.touch()
        pack(a.tag)
        if rc:
            print(f"[{i}] " + ("STOPPED: --max-usd reached" if rc == 124 else f"FAILED, see outputs/_logs/{i}.log") + "; the queue stops here", flush=True)
            break
    pack(a.tag, wait=True)
    lock.unlink()
    (O / "_state" / "queue.end").write_text("done" if not rc else "stopped")
    print(("ALL JOBS DONE" if not rc else "QUEUE STOPPED") + f": machine cost so far ${uptime_h() * a.usd_h:.2f}. The machine is still billed, and may be billed even when powered off: fetch results_{a.tag}.zip, then DELETE it.", flush=True)
    return 1 if rc else 0


def cmd_status(a):
    print(f"{gpu()}; up {uptime_h():.2f} h; GPU load {out('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader')}")
    for f in sorted((ROOT / "outputs/_state").glob("*")):
        if f.suffix in (".seconds", ".done"):
            print(f"  {f.name}: {f.read_text()[:8] or 'yes'}")
    logs = sorted((ROOT / "outputs/_logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
    if logs:  # progress lines only: no score is shown here
        keep = [x for x in logs[-1].read_text(errors="replace").splitlines() if re.search(r"^views |epoch \d+ done|generated \d+/|^\[vm\]|Error|merged weights", x)]
        print(f"  {logs[-1].name}:", *keep[-6:], sep="\n    ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup"); p.add_argument("--models", default="qwen35_9b"); p.add_argument("--envs", default="q35,vllm", help="lock files llm/locks/modal-<name>.txt"); p.add_argument("--disk", default="", help="mount point of the large disk")
    p = sub.add_parser("run"); p.add_argument("--tag", required=True); p.add_argument("--jobs", required=True)
    p.add_argument("--usd-h", type=float, required=True); p.add_argument("--max-usd", type=float, required=True); p.add_argument("--poll", type=float, default=20)
    p.add_argument("--poweroff-min", type=int, default=0, help="power the machine off this many minutes after the queue ends, fails or reaches the budget (0 = never; cancel with: shutdown -c)")
    p = sub.add_parser("status"); p.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "run" and a.poweroff_min:
        try:
            rc = cmd_run(a)
        except Exception:  # not SystemExit: a queue that did not start, or that runs already, must not power the machine off
            traceback.print_exc()
            rc = 1
        os.sync()
        sh(f"sudo shutdown -h +{a.poweroff_min}")
        return rc
    return {"setup": cmd_setup, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
