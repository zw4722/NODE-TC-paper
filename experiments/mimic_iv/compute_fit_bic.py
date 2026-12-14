"""Observed-data log-likelihood and BIC of a fitted MIMIC-IV NODE-TC model (Fig. 3a, Extended Data Fig. 2).

The likelihood is evaluated on the fitted patients with the same preprocessing as run_clustering.py. The number of
parameters counts the network weights, the log-variances and the K - 1 free mixture weights; BIC uses the number of
patients.
Usage: python experiments/mimic_iv/compute_fit_bic.py --fit-dir results/mimic_iv/kscan/k4
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from node_tc import NODETrajectoryCluster
from node_tc.estimator import TrajectoryDatasetCollateFunc

from common import COHORT, OBSERVATIONS
from run_clustering import prepare_data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fit-dir", type=Path, required=True)
    p.add_argument("--cohort", type=Path, default=COHORT)
    p.add_argument("--observations", type=Path, default=OBSERVATIONS)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    summary = json.loads((a.fit_dir / "summary.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        variables = Path(tmp) / "variables.json"
        variables.write_text(json.dumps(summary["variables"]))
        prep = argparse.Namespace(cohort=a.cohort, observations=a.observations, variables_json=variables,
                                  min_timepoints=3)
        dataset, _, _ = prepare_data(prep)

    est = NODETrajectoryCluster.load_model(a.fit_dir / "model.pt", device=a.device)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, collate_fn=TrajectoryDatasetCollateFunc())
    total_ll, n_observed = 0.0, 0
    est.model_.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(a.device) for k, v in batch.items()}
            ll = est.model_.get_log_likelihoods(batch)
            total_ll += torch.logsumexp(ll + est.model_.log_prior[None, :], dim=1).sum().item()
            n_observed += int(batch["feature_mask"].sum().item())
    k = int(summary["num_clusters"])
    n_params = sum(v.numel() for v in est.model_.parameters() if v.requires_grad)
    n_params += int(est.model_.log_vars.numel()) + k - 1          # EM parameters
    n = len(dataset)
    result = {"k": k, "seed": int(summary["seed"]), "n_patients": n, "n_observed_values": n_observed,
              "log_likelihood": total_ll, "n_parameters": n_params,
              "bic_patient": -2 * total_ll + n_params * math.log(n),
              "bic_observation": -2 * total_ll + n_params * math.log(max(n_observed, 2))}
    (a.fit_dir / "likelihood_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
