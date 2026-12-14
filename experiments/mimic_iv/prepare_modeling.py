"""Modeling cohort and candidate variables.

Patients with at least 3 observed hours and at least 15 observed variables in the window t0 - 24 h to t0 + 48 h form
the modeling cohort; variables observed in at least 70 % of the cohort patients are the model inputs (24 variables,
fixed in configs/mimic_iv_variables.json).
Usage: python experiments/mimic_iv/prepare_modeling.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import COHORT_DIR, DATA, TRAJ_DIR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=Path, default=COHORT_DIR / "cohort_primary_clean.parquet")
    p.add_argument("--trajectories", type=Path, default=TRAJ_DIR)
    p.add_argument("--output-dir", type=Path, default=DATA / "modeling")
    p.add_argument("--min-coverage", type=float, default=0.70)
    p.add_argument("--min-hours", type=int, default=3)
    p.add_argument("--min-variables", type=int, default=15)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_parquet(args.cohort)
    coverage = pd.read_csv(args.trajectories / "candidate_variable_coverage.csv")
    quality = pd.read_csv(args.trajectories / "patient_observation_quality.csv")

    variables = coverage.loc[coverage["patient_coverage"] >= args.min_coverage, "var_name"].tolist()
    eligible_ids = quality.loc[(quality["n_hours"] >= args.min_hours)
                               & (quality["n_variables"] >= args.min_variables), "subject_id"]
    eligible = cohort[cohort["subject_id"].isin(eligible_ids)].copy()
    eligible["admission_year"] = pd.to_datetime(eligible["intime"]).dt.year
    year_counts = eligible["admission_year"].value_counts()
    eligible["year_stratum"] = eligible["admission_year"].where(eligible["admission_year"].map(year_counts) >= 2, -1)
    eligible.to_parquet(args.output_dir / "cohort_modeling_all.parquet", index=False)
    (args.output_dir / "selected_variables.json").write_text(json.dumps(variables, indent=2), encoding="utf-8")
    metadata = {"min_patient_coverage": args.min_coverage, "min_hours": args.min_hours,
                "min_variables": args.min_variables, "variables": variables, "n_modeling": len(eligible)}
    (args.output_dir / "modeling_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
