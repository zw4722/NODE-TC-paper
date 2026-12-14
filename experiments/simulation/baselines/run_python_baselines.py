"""Run the Python comparison methods (GBMTM, Grid-HMM, DTW k-means, HMM mixture) on every dataset of a task table.

Usage (from the repository root):
  OMP_NUM_THREADS=1 python experiments/simulation/baselines/run_python_baselines.py \
      --tasks data/simulation/tasks.csv --out results/simulation/labels --workers 16
Output: <out>/<method>/<task>.csv with columns id, pred. Finished tasks are skipped.
"""
import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gbmtm  # noqa: E402
import hmm_methods  # noqa: E402

METHODS = ["gbmtm", "grid_hmm", "dtw_kmeans", "hmm_mixture"]


def run(job):
    out, task, data_dir, K, method = job
    f = Path(out) / method / f"{task}.csv"
    if f.exists():
        return f"[{task}] {method} skip"
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "gbmtm":
            ids, pid, t, Y = gbmtm.load(data_dir)
            _, pred, _ = gbmtm.fit_gbmtm(pid, t, Y, K)
        elif method == "grid_hmm":
            ids, X = hmm_methods.load_grid(data_dir)
            pred, _, _ = hmm_methods.grid_hmm(X, K)
        else:
            ids, seqs = hmm_methods.load_sequences(data_dir)
            pred = hmm_methods.dtw_kmeans(seqs, K) if method == "dtw_kmeans" else hmm_methods.hmm_mixture(seqs, K)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "pred": pred}).to_csv(f, index=False)
    return f"[{task}] {method} {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/simulation/tasks.csv")
    ap.add_argument("--out", default="results/simulation/labels")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tasks = pd.read_csv(a.tasks)
    jobs = [(a.out, r.task, r.data_dir, int(r.k), m) for m in a.methods.split(",") for r in tasks.itertuples()]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
