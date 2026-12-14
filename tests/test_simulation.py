"""The simulation generator is deterministic for a given seed and writes the documented files.
Run: pytest tests/test_simulation.py"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "2"}


def simulate(out, seed=7, k=3, d=4):
    subprocess.run([sys.executable, "experiments/simulation/simulate.py", "--data_dir", str(out), "--obs_dim", str(d),
                    "--num_patients", "50", "--num_clusters", str(k), "--missing_rate", "0.3", "--noise_std", "0.3",
                    "--num_time_interval", "3", "6", "--seed", str(seed), "--no_timestamp"],
                   cwd=REPO, env=ENV, check=True, capture_output=True)
    return out / "tipping" / f"tipping_seed{seed}"


def test_files_and_shapes(tmp_path):
    p = simulate(tmp_path)
    for f in ["observations.csv", "meta.csv", "true_latent.csv", "scenario.json", "args.json"]:
        assert (p / f).exists(), f
    obs = pd.read_csv(p / "observations.csv", index_col=0)          # index: individual id
    assert list(obs.columns) == ["t", "x0", "x1", "x2", "x3"]
    meta = pd.read_csv(p / "meta.csv", index_col=0)
    assert meta.label.nunique() == 3
    assert set(obs.index) <= set(meta.index)
    assert obs.groupby(level=0).t.apply(lambda t: t.is_unique).all()
    assert json.loads((p / "args.json").read_text())["seed"] == 7


def test_same_seed_same_data(tmp_path):
    a, b = simulate(tmp_path / "a"), simulate(tmp_path / "b")
    for f in ["observations.csv", "meta.csv"]:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
