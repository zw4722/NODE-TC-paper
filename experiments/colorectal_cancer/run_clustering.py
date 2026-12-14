"""Fit NODE-TC to the colorectal cancer cohort for one number of clusters K.

Input: data/crc/long_preop0.csv (prepare_data.py) and the survival table. Each patient's results of the 14
variables within 0-3 years after surgery are averaged per day; patients with at least two measurement days are
kept (3,314). Values are z-scored per variable over all retained measurement days. The defaults are the settings of
the paper: latent dimension 14 (identity decoder), shared initial state, temperature 10 -> 1, 50 epochs, batch size
64, learning rate 1e-3, seed 1.

Writes to --output-dir: model.pt, history.csv, cluster_results.csv (patient, follow-up, cluster, responsibilities),
information_criteria.csv (observed-data log-likelihood, number of parameters, patient-level BIC, smallest cluster),
obs_scaler.csv, feature_names.csv, patient_meta.csv, args.json.
Usage: python experiments/colorectal_cancer/run_clustering.py --num-clusters 3 --output-dir results/crc/kscan/k3
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from common import ID, LONG, MEASURE_DATE, SURGERY_DATE, SURV, VARIABLES, WINDOW
from node_tc import NODETrajectoryCluster
from node_tc.estimator import TrajectoryDatasetCollateFunc

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("crc")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class Sample:
    id: int
    patient_id: str
    t: np.ndarray
    obs: np.ndarray
    obs_mask: np.ndarray
    death: int | None
    survival_time: float | None
    recurrence: int | None
    recurrence_free_time: float | None


def _optional(row: pd.Series, col: str, as_int: bool = False):
    value = row.get(col, np.nan)
    if pd.isna(value):
        return None
    return int(value) if as_int else value


def build_samples(long_path, surv_path, variables, time_range, min_obs):
    long = pd.read_csv(long_path, low_memory=False)
    surv = pd.read_csv(surv_path, low_memory=False)
    long[ID] = long[ID].astype(str).str.strip()
    surv[ID] = surv[ID].astype(str).str.strip()
    long = long[long[ID].isin(set(surv[ID]))].copy()

    long[SURGERY_DATE] = long[ID].map(surv.set_index(ID)[SURGERY_DATE])
    long[MEASURE_DATE] = pd.to_datetime(long[MEASURE_DATE], errors="coerce")
    long[SURGERY_DATE] = pd.to_datetime(long[SURGERY_DATE], errors="coerce")
    long["t_days"] = (long[MEASURE_DATE] - long[SURGERY_DATE]).dt.days.astype(float) / 365.0
    long = long.dropna(subset=["t_days"])
    long = long[(long["t_days"] >= time_range[0]) & (long["t_days"] <= time_range[1])].copy()

    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    agg = long.groupby([ID, "t_days", "var_name"])["value"].mean().reset_index()
    wide = agg.pivot_table(index=[ID, "t_days"], columns="var_name", values="value", aggfunc="mean").reset_index()
    wide.columns.name = None
    missing = [v for v in variables if v not in wide.columns]
    if missing:
        raise ValueError(f"variables absent from the data: {missing}")
    wide = wide[[ID, "t_days"] + list(variables)]

    vals = wide[variables].to_numpy(dtype=float)
    mean, std = np.nanmean(vals, axis=0), np.nanstd(vals, axis=0)
    std[std < 1e-8] = 1.0

    surv_idx = surv.set_index(ID)
    samples, skipped = [], 0
    for pid, grp in wide.groupby(ID):
        grp = grp.sort_values("t_days")
        t = grp["t_days"].to_numpy(dtype=float)
        raw = grp[variables].to_numpy(dtype=float)
        ok = ~np.all(np.isnan(raw), axis=1)
        t, raw = t[ok], raw[ok]
        if len(t) < min_obs:
            skipped += 1
            continue
        obs = (raw - mean) / std
        mask = np.isfinite(obs)
        row = surv_idx.loc[pid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        samples.append(Sample(len(samples), str(pid), t, np.where(mask, obs, 0.0), mask,
                              _optional(row, "Death", True), _optional(row, "Survival_Time"),
                              _optional(row, "Recurrence", True), _optional(row, "Recurrence_free_Time")))
    logger.info("%d patients, %d skipped with fewer than %d measurement days", len(samples), skipped, min_obs)
    return samples, mean, std


class TorchDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {"id": int(s.id), "t": torch.tensor(s.t, dtype=torch.float32),
                "x": torch.tensor(s.obs, dtype=torch.float32),
                "x_mask": torch.tensor(s.obs_mask, dtype=torch.float32)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--long-path", default=str(LONG))
    p.add_argument("--surv-path", default=str(SURV))
    p.add_argument("--variables", nargs="+", default=VARIABLES)
    p.add_argument("--time-range", nargs=2, type=float, default=list(WINDOW))
    p.add_argument("--min-obs", type=int, default=2)
    p.add_argument("--num-clusters", type=int, required=True)
    p.add_argument("--latent-dim", type=int, default=14)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--encoder-type", default="mlp")
    p.add_argument("--l1-lambda", type=float, default=1e-3)
    p.add_argument("--temp-start", type=float, default=10.0)
    p.add_argument("--temp-end", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples, mean, std = build_samples(args.long_path, args.surv_path, args.variables, args.time_range, args.min_obs)

    pd.DataFrame({"var_name": args.variables}).to_csv(out / "feature_names.csv", index=False)
    pd.DataFrame({"var_name": args.variables, "mean": mean, "std": std}).to_csv(out / "obs_scaler.csv", index=False)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    meta = pd.DataFrame([{"id": s.id, "patient_id": s.patient_id, "n_obs": len(s.t), "t_min": float(s.t.min()),
                          "t_max": float(s.t.max()), "death": s.death, "survival_time": s.survival_time,
                          "recurrence": s.recurrence, "recurrence_free_time": s.recurrence_free_time}
                         for s in samples])
    meta.to_csv(out / "patient_meta.csv", index=False)

    data = TorchDataset(samples)
    est = NODETrajectoryCluster(
        num_clusters=args.num_clusters, batch_size=args.batch_size, num_workers=0, learning_rate=args.lr,
        num_epochs=args.epochs, latent_dim=args.latent_dim, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        encoder_type=args.encoder_type, l1_lambda=args.l1_lambda, temp_start=args.temp_start,
        temp_end=args.temp_end, bn=False, adjoint=False, device=args.device, seed=args.seed,
        update_nn_params_epochs_every_round=1)
    est.fit(data, label_key=None, static_vars_key=None)

    # observed-data log-likelihood log sum_k pi_k p(x_i | k), summed over patients
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        collate_fn=TrajectoryDatasetCollateFunc(static_vars_key=None))
    est.model_.eval()
    loglik = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (torch.nan_to_num(v) if v.is_floating_point() else v).to(args.device)
                     for k, v in batch.items()}
            loglik += torch.logsumexp(est.model_.get_log_likelihoods(batch) + est.model_.log_prior, dim=1).sum().item()
    # the K mixing proportions (a buffer updated by EM) add K - 1 free parameters
    n_par = sum(p.numel() for p in est.model_.parameters()) + args.num_clusters - 1
    sizes = np.bincount(est.responsibilities_.argmax(axis=1), minlength=args.num_clusters)
    pd.DataFrame([{"n_patients": len(samples), "num_clusters": args.num_clusters, "log_likelihood": loglik,
                   "n_parameters": n_par, "patient_level_bic": -2.0 * loglik + n_par * np.log(len(samples)),
                   "min_cluster_n": int(sizes.min()), "min_cluster_fraction": float(sizes.min() / len(samples))}]
                 ).to_csv(out / "information_criteria.csv", index=False)

    est.save_model(out / "model.pt")
    est.save_history(out / "history.csv")
    resp = est.responsibilities_
    meta["cluster"] = resp.argmax(axis=1)
    for k in range(args.num_clusters):
        meta[f"resp_{k}"] = resp[:, k]
    meta.to_csv(out / "cluster_results.csv", index=False)
    logger.info("log-likelihood %.3f; cluster sizes %s; written to %s", loglik, sizes.tolist(), out)


if __name__ == "__main__":
    main()
