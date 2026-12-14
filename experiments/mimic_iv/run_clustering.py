"""Fit NODE-TC with K clusters to the MIMIC-IV trajectories.

Settings of the reported fits (Supplementary Table S1): 24 variables (configs/mimic_iv_variables.json), latent
dimension 24 with identity decoder, temperature 10 -> 1, 50 epochs, batch size 128, learning rate 1e-3, seed 1,
patients with at least 3 observed hours. Values are standardised with the cohort mean and standard deviation.
Writes cluster_results.csv (labels and responsibilities), model.pt, history.csv and summary.json to --output-dir.
Usage: python experiments/mimic_iv/run_clustering.py --num-clusters 4 --output-dir results/mimic_iv/kscan/k4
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
from torch.utils.data import Dataset

from node_tc import NODETrajectoryCluster

from common import COHORT, OBSERVATIONS, VARIABLES_JSON


LOG = logging.getLogger("mimic_nodetc")


@dataclass
class MimicSample:
    id: int
    subject_id: int
    t: np.ndarray
    x: np.ndarray
    x_mask: np.ndarray


class MimicDataset(Dataset):
    def __init__(self, samples: list[MimicSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        return {
            "id": torch.tensor(sample.id, dtype=torch.long),
            "t": torch.tensor(sample.t, dtype=torch.float32),
            "x": torch.tensor(sample.x, dtype=torch.float32),
            "x_mask": torch.tensor(sample.x_mask, dtype=torch.bool),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--observations", type=Path, default=OBSERVATIONS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-clusters", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variables-json", type=Path, default=VARIABLES_JSON,
                        help="Ordered list of the input variables.")
    parser.add_argument("--min-timepoints", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--temp-start", type=float, default=10.0)
    parser.add_argument("--temp-end", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_data(args: argparse.Namespace) -> tuple[MimicDataset, pd.DataFrame, dict]:
    cohort = pd.read_parquet(args.cohort)
    obs = pd.read_parquet(args.observations)
    required_cohort = {"subject_id"}
    required_obs = {"subject_id", "t_hour", "var_name", "value"}
    if not required_cohort.issubset(cohort.columns):
        raise ValueError(f"Cohort is missing columns: {required_cohort - set(cohort.columns)}")
    if not required_obs.issubset(obs.columns):
        raise ValueError(f"Observations are missing columns: {required_obs - set(obs.columns)}")

    cohort = cohort.drop_duplicates("subject_id", keep="first").copy()
    obs = obs[obs["subject_id"].isin(cohort["subject_id"])].copy()
    obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
    obs = obs.replace([np.inf, -np.inf], np.nan).dropna(subset=["value", "t_hour"])
    obs = (
        obs.groupby(["subject_id", "t_hour", "var_name"], as_index=False)["value"]
        .mean()
    )

    coverage = (
        obs.groupby("var_name")["subject_id"].nunique()
        .div(len(cohort))
        .sort_values(ascending=False)
        .rename("patient_coverage")
        .reset_index()
    )
    variables = json.loads(args.variables_json.read_text(encoding="utf-8"))
    missing = sorted(set(variables) - set(obs["var_name"].unique()))
    if missing:
        raise ValueError(f"Variables absent from the observations: {missing}")
    obs = obs[obs["var_name"].isin(variables)].copy()

    wide = obs.pivot(index=["subject_id", "t_hour"], columns="var_name", values="value").reset_index()
    variables = [v for v in variables if v in wide.columns]
    eligible = (
        wide.groupby("subject_id")["t_hour"].nunique()
        .loc[lambda x: x >= args.min_timepoints]
        .index
    )
    wide = wide[wide["subject_id"].isin(eligible)].copy()

    means = wide[variables].mean()
    stds = wide[variables].std(ddof=0).replace(0, 1.0)
    scaled = (wide[variables] - means) / stds
    wide.loc[:, variables] = scaled

    samples: list[MimicSample] = []
    for subject_id, group in wide.groupby("subject_id", sort=True):
        group = group.sort_values("t_hour")
        values = group[variables].to_numpy(dtype=np.float32)
        mask = np.isfinite(values)
        samples.append(
            MimicSample(
                id=len(samples),
                subject_id=int(subject_id),
                t=group["t_hour"].to_numpy(dtype=np.float32),
                x=np.where(mask, values, 0.0).astype(np.float32),
                x_mask=mask,
            )
        )

    metadata = {
        "cohort_n": int(len(cohort)),
        "observation_patient_n": int(obs["subject_id"].nunique()),
        "model_patient_n": int(len(samples)),
        "time_min": float(obs["t_hour"].min()),
        "time_max": float(obs["t_hour"].max()),
        "variables": variables,
        "means": {k: float(v) for k, v in means[variables].items()},
        "stds": {k: float(v) for k, v in stds[variables].items()},
        "coverage": coverage.to_dict(orient="records"),
    }
    return MimicDataset(samples), cohort, metadata


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_seed(args.seed)
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset, cohort, metadata = prepare_data(args)
    LOG.info("Prepared %d patients and %d variables", len(dataset), len(metadata["variables"]))
    estimator = NODETrajectoryCluster(
        num_clusters=args.num_clusters,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        device=args.device,
        seed=args.seed,
        temp_start=args.temp_start,
        temp_end=args.temp_end,
    )
    estimator.fit(dataset, static_vars_key=None, label_key=None)
    responsibilities = estimator.responsibilities_
    labels = responsibilities.argmax(axis=1)

    rows = []
    for sample in dataset.samples:
        row = {"subject_id": sample.subject_id, "cluster": int(labels[sample.id])}
        row.update({f"resp_{k}": float(responsibilities[sample.id, k]) for k in range(args.num_clusters)})
        rows.append(row)
    result = pd.DataFrame(rows).merge(cohort, on="subject_id", how="left", validate="one_to_one")
    result.to_csv(run_dir / "cluster_results.csv", index=False)
    estimator.save_model(run_dir / "model.pt")
    estimator.save_history(run_dir / "history.csv")

    counts = pd.Series(labels).value_counts().sort_index()
    summary = {
        **metadata,
        "num_clusters": args.num_clusters,
        "seed": args.seed,
        "cluster_counts": {str(k): int(v) for k, v in counts.items()},
        "cluster_fractions": {str(k): float(v / len(labels)) for k, v in counts.items()},
        "min_cluster_fraction": float(counts.min() / len(labels)),
        "mean_assignment_entropy": float(
            np.mean(-(responsibilities * np.log(responsibilities + 1e-12)).sum(axis=1))
        ),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    LOG.info("Saved run to %s; cluster counts=%s", run_dir, counts.to_dict())


if __name__ == "__main__":
    main()
