"""Generate the 1,620 simulated datasets of the simulation study and write the task table.

Critical-transition scenario (Methods, "Simulation data generation"), 1,000 individuals per dataset, three static
covariates, observation window [0, 10]. Factors:
    planned visits per individual (2-3, 3-5, 4-8, including t = 0) x probability that a planned visit is missing
    (0.1, 0.3) x noise SD (0.1, 0.3, 0.5) x number of variables D (5, 10, 20) x number of clusters K (3, 4, 5),
    with ten datasets (seeds 1101-1110) per condition: 6 x 27 x 10 = 1,620 datasets.
With the same seed, the clusters, cluster dynamics and initial states are identical across the visit and missingness
settings; only the visit times and missing visits differ.

Usage (from the repository root): python experiments/simulation/make_data.py --workers 16
Output: data/simulation/<condition>/tipping/tipping_seed<seed>/ and the task table data/simulation/tasks.csv
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

N = 1000
# (planned visits drawn from [lo, hi), probability that a planned visit is missing)
VISITS_MISSING = [((2, 4), 0.1), ((3, 6), 0.1), ((4, 9), 0.1), ((2, 4), 0.3), ((3, 6), 0.3), ((4, 9), 0.3)]
NOISE = [0.1, 0.3, 0.5]
DIMS = [5, 10, 20]
K = [3, 4, 5]
SEEDS = list(range(1101, 1111))
ROOT = Path("data/simulation")
SIMULATE = Path(__file__).resolve().parent / "simulate.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    rows, jobs = [], []
    for (lo, hi), miss in VISITS_MISSING:
        for noise, d, k, seed in itertools.product(NOISE, DIMS, K, SEEDS):
            condition = f"n{N}_v{lo}-{hi - 1}_miss{miss}_noise{noise}_d{d}_k{k}"
            sim_dir = ROOT / condition
            data_dir = sim_dir / "tipping" / f"tipping_seed{seed}"
            rows.append(dict(task=f"{condition}_seed{seed}", visits=f"{lo}-{hi - 1}", missing=miss, noise=noise,
                             obs_dim=d, k=k, seed=seed, data_dir=data_dir.as_posix()))
            if not (data_dir / "observations.csv").exists():
                jobs.append([sys.executable, str(SIMULATE), "--mechanism", "tipping", "--data_dir", str(sim_dir),
                             "--obs_dim", str(d), "--static_dim", "3", "--num_patients", str(N),
                             "--num_clusters", str(k), "--noise_std", str(noise), "--missing_rate", str(miss),
                             "--num_time_interval", str(lo), str(hi), "--time_max", "10", "--seed", str(seed),
                             "--no_timestamp"])

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode != 0:
            print("ERROR", " ".join(cmd), p.stderr[-300:], flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))

    tasks = pd.DataFrame(rows)
    missing = [d for d in tasks.data_dir if not (Path(d) / "observations.csv").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} datasets were not generated, e.g. {missing[:3]}")
    tasks.to_csv(ROOT / "tasks.csv", index=False)
    print(f"generated {len(jobs)} datasets; {len(tasks)} tasks -> {ROOT / 'tasks.csv'}")


if __name__ == "__main__":
    main()
