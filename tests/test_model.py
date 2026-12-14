"""Unit tests of the data collation and a short end-to-end fit on CPU. Run: pytest tests/test_model.py"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from node_tc.estimator import TrajectoryDatasetCollateFunc

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "2"}


def item(i, t, x):
    return {"id": torch.tensor(i), "t": torch.tensor(t, dtype=torch.float32), "x": torch.tensor(x, dtype=torch.float32)}


def test_collate_common_time_grid_and_masks():
    batch = [item(0, [0.0, 1.0], [[1.0, float("nan")], [2.0, 3.0]]),
             item(1, [0.5], [[4.0, 5.0]])]
    out = TrajectoryDatasetCollateFunc()(batch)
    assert out["t"].tolist() == [0.0, 0.5, 1.0]
    assert out["x"].shape == (2, 3, 2)
    assert out["mask"].tolist() == [[1, 0, 1], [0, 1, 0]]
    # a missing value is masked and set to zero
    assert out["feature_mask"][0, 0].tolist() == [1, 0]
    assert out["x"][0, 0].tolist() == [1.0, 0.0]
    assert out["id"].tolist() == [0, 1]


def test_collate_rejects_repeated_times():
    with pytest.raises(ValueError, match="Repeated observation times"):
        TrajectoryDatasetCollateFunc()([item(0, [0.0, 1.0, 1.0], [[1.0], [2.0], [3.0]])])


def test_short_fit(tmp_path):
    """Simulate 60 individuals and fit NODE-TC for two epochs."""
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=REPO, env=ENV, check=True, capture_output=True)  # noqa: E731
    run("experiments/simulation/simulate.py", "--data_dir", str(tmp_path / "data"), "--obs_dim", "3",
        "--num_patients", "60", "--num_clusters", "2", "--num_time_interval", "3", "6", "--seed", "1",
        "--no_timestamp")
    run("experiments/simulation/train_nodetc.py", "--data_dir", str(tmp_path / "data/tipping/tipping_seed1"),
        "--task", "t", "--k", "2", "--epochs", "2", "--latent_dim", "2", "--out_dir", str(tmp_path / "out"),
        "--device", "cpu")
    res = json.loads((tmp_path / "out/t/result.json").read_text())
    assert {"marginal_ll", "ari", "nmi"} <= set(res)
    labels = pd.read_csv(tmp_path / "out/t/labels.csv")
    assert len(labels) == 60 and set(labels.pred) <= {0, 1}
    assert len(pd.read_csv(tmp_path / "out/t/history.csv")) == 2
