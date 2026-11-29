"""Exploration jobs on Modal: app `dc-explore`, the team's private volume `deezcovery-dc` mounted at /vol.
Reads /vol/data (the main pipeline's 100,000-query tree, never written), writes only under /vol/explore.

  uv run --no-project --with modal modal run --detach explore/modal_x.py --cmd "python -m explore.bench" --name bench
The command runs from data_challenge/ with DC_EXPLORE=/vol/explore; its output goes to /vol/explore/logs/<name>.log.
"""
import subprocess
import threading
import time

import modal

app = modal.App("dc-explore")
vol = modal.Volume.from_name("deezcovery-dc")
_base = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgomp1")
         .pip_install("numpy==2.5.5", "scipy==1.18.1", "pyarrow==26.0.1", "polars==2.2.0", "duckdb==2.0.1",
                      "numba==0.68.1", "scikit-learn==1.9.1", "lightgbm==4.7.0"))


def _code(img):
    return (img.add_local_dir("dc", "/root/Deezer_Hack/data_challenge/dc", ignore=["__pycache__"])
            .add_local_dir("explore", "/root/Deezer_Hack/data_challenge/explore", ignore=["__pycache__"]))


image = _code(_base)
image_gpu = _code(_base.pip_install("torch"))


def _run(cmd, name, code=b""):
    import io
    import os
    import tarfile
    try:
        vol.reload()                           # a warm container otherwise keeps the volume as it was when it started
    except Exception as e:
        print("volume reload failed:", e, flush=True)
    os.makedirs("/vol/explore/logs", exist_ok=True)
    if code:                                   # the caller's current explore/*.py: a warm container may hold an older image
        with tarfile.open(fileobj=io.BytesIO(code), mode="r:gz") as t:
            t.extractall("/root/Deezer_Hack/data_challenge")
    if not os.path.exists("/root/Deezer_Hack/data"):
        os.symlink("/vol/data", "/root/Deezer_Hack/data")
    n = os.cpu_count() or 16
    env = dict(os.environ, PYTHONPATH="/root/Deezer_Hack/data_challenge", PYTHONUNBUFFERED="1", DC_EXPLORE="/vol/explore",
               LGB_THREADS=str(n), DC_PROCS=str(n), ON_MODAL="1")
    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception:
                pass
    threading.Thread(target=committer, daemon=True).start()
    t0 = time.time()
    with open(f"/vol/explore/logs/{name}.log", "a") as log:
        log.write(f"\n===== {name} started {time.strftime('%H:%M:%S')} UTC: {cmd}\n"); log.flush()
        p = subprocess.Popen(["bash", "-c", cmd], cwd="/root/Deezer_Hack/data_challenge", env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line); log.flush()
        rc = p.wait()
        log.write(f"===== {name} exit {rc} after {time.time() - t0:.0f} s\n")
    stop.set()
    vol.commit()
    return rc


@app.function(image=image, volumes={"/vol": vol}, cpu=16, memory=65536, timeout=3 * 3600, max_containers=8)
def job(cmd, name, code=b""):
    return _run(cmd, name, code)


@app.function(image=image, volumes={"/vol": vol}, cpu=32, memory=131072, timeout=3 * 3600, max_containers=2)
def big_job(cmd, name, code=b""):
    return _run(cmd, name, code)


@app.function(image=image_gpu, volumes={"/vol": vol}, gpu="L40S", cpu=16, memory=98304, timeout=3 * 3600,
              max_containers=5)
def gpu_job(cmd, name, code=b""):
    return _run(cmd, name, code)


@app.local_entrypoint()
def main(cmd: str, name: str, big: bool = False, wait: bool = False):
    fn = big_job if big else job
    if wait:
        print("exit code", fn.remote(cmd, name))
    else:
        print("spawned", name, fn.spawn(cmd, name).object_id)
