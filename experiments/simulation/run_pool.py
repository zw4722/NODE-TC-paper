"""Parallel scheduler for the NODE-TC fits of the simulation study.

Several pools (for example one on the GPU and one on CPU cores) can share one task table: each fit is claimed with an
atomic mkdir, and finished fits are skipped.
Usage (from the repository root): see experiments/simulation/run_nodetc.sh
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

TRAIN = Path(__file__).resolve().parent / "train_nodetc.py"

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="data/simulation/tasks.csv")
ap.add_argument("--out_dir", default="results/simulation/nodetc")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--device", default="auto")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--timeout_h", type=float, default=4.0)
a = ap.parse_args()

tasks = pd.read_csv(a.tasks)
env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
           MKL_NUM_THREADS=str(a.threads))
if a.device == "cpu":
    env["CUDA_VISIBLE_DEVICES"] = ""


def claim(task):
    out = os.path.join(a.out_dir, task)
    if os.path.exists(os.path.join(out, "result.json")):
        return False
    os.makedirs(a.out_dir, exist_ok=True)
    try:
        os.mkdir(out + ".claim")
        return True
    except FileExistsError:
        return False


def run(t):
    if not claim(t.task):
        return
    cmd = [sys.executable, str(TRAIN), "--data_dir", t.data_dir, "--task", t.task, "--k", str(int(t.k)),
           "--latent_dim", str(int(t.obs_dim)), "--zero_static", "--out_dir", a.out_dir, "--device", a.device]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=a.timeout_h * 3600)
        tail = (p.stdout.strip().splitlines() or [""])[-1] if p.returncode == 0 else "ERROR " + p.stderr[-500:]
    except subprocess.TimeoutExpired:
        tail = f"TIMEOUT after {a.timeout_h} h"
    print(f"[{t.task} {a.device}] {tail}", flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, tasks.itertuples()))
print("done", flush=True)
