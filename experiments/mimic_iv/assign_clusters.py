"""Assign patients to the clusters of a fitted NODE-TC model (cross-fitting test folds).

The values are standardised with the means and standard deviations of the fit (summary.json); the label is the
cluster with the largest posterior probability.
Usage: python experiments/mimic_iv/assign_clusters.py --fit-dir FIT --cohort COHORT.parquet --output-dir OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from node_tc import NODETrajectoryCluster
from node_tc.estimator import TrajectoryDatasetCollateFunc

from common import OBSERVATIONS
from run_clustering import MimicDataset, MimicSample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--fit-dir", type=Path, required=True, help="Output directory of run_clustering.py")
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--observations", type=Path, default=OBSERVATIONS)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--min-timepoints", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    a = parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.fit_dir / "summary.json").read_text())
    variables = meta["variables"]
    means = pd.Series(meta["means"]).reindex(variables)
    stds = pd.Series(meta["stds"]).reindex(variables).replace(0, 1.0)
    cohort = pd.read_parquet(a.cohort).drop_duplicates("subject_id", keep="first")
    obs = pd.read_parquet(a.observations)
    obs = obs[obs.subject_id.isin(cohort.subject_id) & obs.var_name.isin(variables)].copy()
    obs.value = pd.to_numeric(obs.value, errors="coerce")
    obs = obs.replace([np.inf, -np.inf], np.nan).dropna(subset=["value", "t_hour"])
    obs = obs.groupby(["subject_id", "t_hour", "var_name"], as_index=False).value.mean()
    wide = obs.pivot(index=["subject_id", "t_hour"], columns="var_name", values="value").reset_index()
    for v in variables:
        if v not in wide: wide[v] = np.nan
    eligible = wide.groupby("subject_id").t_hour.nunique().loc[lambda x: x >= a.min_timepoints].index
    wide = wide[wide.subject_id.isin(eligible)]
    wide.loc[:, variables] = (wide[variables] - means) / stds
    samples = []
    for sid, g in wide.groupby("subject_id", sort=True):
        g = g.sort_values("t_hour"); values = g[variables].to_numpy(np.float32); mask = np.isfinite(values)
        samples.append(MimicSample(len(samples), int(sid), g.t_hour.to_numpy(np.float32),
                                   np.where(mask, values, 0).astype(np.float32), mask))
    dataset = MimicDataset(samples)
    est = NODETrajectoryCluster.load_model(a.fit_dir / "model.pt", device=a.device)
    assert est.model_ is not None
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False,
                        collate_fn=TrajectoryDatasetCollateFunc())
    all_resp, all_ids = [], []
    est.model_.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(a.device)
                     for k, v in batch.items()}
            ll = est.model_.get_log_likelihoods(batch)
            resp = torch.softmax(ll + est.model_.log_prior, dim=1)
            all_resp.append(resp.cpu()); all_ids.append(batch["id"].cpu())
    ids = torch.cat(all_ids).numpy(); resp = torch.cat(all_resp).numpy()
    order = np.argsort(ids); resp = resp[order]
    labels = resp.argmax(1); k = resp.shape[1]
    rows = []
    for s in samples:
        row = {"subject_id": s.subject_id, "cluster": int(labels[s.id])}
        row.update({f"resp_{j}": float(resp[s.id, j]) for j in range(k)}); rows.append(row)
    result = pd.DataFrame(rows).merge(cohort, on="subject_id", how="left", validate="one_to_one")
    result.to_csv(a.output_dir / "cluster_results.csv", index=False)
    counts = np.bincount(labels, minlength=k)
    summary = {"cohort_n": len(cohort), "assigned_n": len(samples), "num_clusters": k,
               "cluster_counts": {str(i): int(x) for i, x in enumerate(counts)},
               "cluster_fractions": {str(i): float(x/len(labels)) for i, x in enumerate(counts)},
               "mean_assignment_entropy": float(np.mean(-(resp*np.log(resp+1e-12)).sum(1))),
               "variables": variables}
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
