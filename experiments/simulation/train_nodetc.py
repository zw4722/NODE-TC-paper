"""Fit NODE-TC to one simulated dataset.

Settings of the simulation study (Supplementary Table S1): K = true number of clusters, latent dimension = number of
variables D, batch size 64, learning rate 1e-3, 100 epochs, temperature annealed from 5 to 1, seed 1000, parameters
of the last epoch. The static covariates stored with the data are set to zero (--zero_static), so the initial state
is given by the encoder applied to the first observation, z_i(0) = h(x_i1). True labels are used only to report ARI
and NMI.
Usage (from the repository root):
  PYTHONPATH=src python experiments/simulation/train_nodetc.py --data_dir <dataset> --task <name> --k 3 \
      --latent_dim 5 --zero_static --out_dir results/simulation/nodetc
Output: <out_dir>/<task>/{result.json, labels.csv, history.csv}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from node_tc import NODETrajectoryCluster
from node_tc.simulate.dataset import SimulatedDataset


def marginal_ll_and_labels(trainer):
    """Observed-data log-likelihood sum_i logsumexp_k(l_ik + log pi_k) and maximum-posterior labels (temperature 1)."""
    model = trainer.model
    model.eval()
    lls, ids, preds = [], [], []
    with torch.no_grad():
        for batch in trainer.loader:
            batch = {k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(trainer.device)
                     for k, v in batch.items()}
            j = model.get_log_likelihoods(batch) + model.log_prior
            lls.append(torch.logsumexp(j, dim=1).cpu()); preds.append(j.argmax(1).cpu()); ids.append(batch["id"].cpu())
    ids = torch.cat(ids).numpy(); order = np.argsort(ids)
    return float(torch.cat(lls).sum()), ids[order], torch.cat(preds).numpy()[order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--latent_dim", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--zero_static", action="store_true",
                    help="set the static covariates to zero (initial state from the first observation only)")
    ap.add_argument("--out_dir", default="results/simulation/nodetc")
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    a = ap.parse_args()

    out = Path(a.out_dir) / a.task
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    ds = SimulatedDataset.read_csv(Path(a.data_dir))
    if a.zero_static:
        for smp in ds.samples:
            smp.static_vars = np.zeros_like(smp.static_vars)
        ds.static_vars = np.zeros_like(ds.static_vars)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    est = NODETrajectoryCluster(num_clusters=a.k, batch_size=64, learning_rate=1e-3, num_epochs=a.epochs,
                                temp_start=5.0, temp_end=1.0, seed=a.seed, latent_dim=a.latent_dim,
                                checkpoint="last", device=device)
    est.fit(ds, label_key="y", static_vars_key="z" if ds.n_static_vars > 0 else None)

    ll, ids, pred = marginal_ll_and_labels(est.trainer_)
    meta = pd.read_csv(Path(a.data_dir) / "meta.csv", index_col=0)
    y = meta.loc[ids, "label"].to_numpy()
    res = dict(task=a.task, seed=a.seed, latent_dim=a.latent_dim, zero_static=a.zero_static, marginal_ll=ll,
               final_loss=float(est.history_["loss"].iloc[-1]),
               ari=adjusted_rand_score(y, pred), nmi=normalized_mutual_info_score(y, pred))
    pd.DataFrame({"id": ids, "pred": pred}).to_csv(out / "labels.csv", index=False)
    est.history_.to_csv(out / "history.csv", index=False)
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
