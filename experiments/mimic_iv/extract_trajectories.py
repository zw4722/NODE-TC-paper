"""Extract hourly candidate trajectories in T0-24h through T0+48h."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import COHORT_DIR, TRAJ_DIR


# itemid 51244: lymphocytes, % of white blood cells
LAB_ITEMS = {
    51301: "WBC", 51244: "Lymphocytes", 51265: "Platelet",
    50813: "Lactate", 50912: "Creatinine", 51006: "BUN",
    50885: "Bilirubin_Total", 50862: "Albumin", 50878: "AST", 50861: "ALT",
    51222: "Hemoglobin", 51237: "INR", 51275: "PTT",
    50820: "pH", 50882: "Bicarbonate", 50868: "AnionGap",
    50983: "Sodium", 50971: "Potassium", 50902: "Chloride",
}
VITAL_ITEMS = {
    220045: "HeartRate", 220052: "MAP", 220179: "SBP", 220180: "DBP",
    220210: "RespRate", 223762: "Temperature", 220277: "SpO2",
}
RANGES = {
    "WBC": (0.1, 200), "Lymphocytes": (0, 100), "Platelet": (1, 2000),
    "Lactate": (0.1, 30), "Creatinine": (0.1, 20), "BUN": (1, 300),
    "Bilirubin_Total": (0.1, 80), "Albumin": (0.5, 6), "AST": (1, 20000),
    "ALT": (1, 20000), "Hemoglobin": (2, 25), "INR": (0.5, 20), "PTT": (5, 200),
    "pH": (6.5, 8.0), "Bicarbonate": (1, 60), "AnionGap": (0, 60),
    "Sodium": (80, 200), "Potassium": (1, 10), "Chloride": (50, 150),
    "HeartRate": (20, 250), "MAP": (20, 200), "SBP": (30, 300), "DBP": (10, 200),
    "RespRate": (1, 80), "Temperature": (25, 45), "SpO2": (20, 100),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-root", type=Path, required=True)
    p.add_argument("--cohort", type=Path, default=COHORT_DIR / "cohort_primary_clean.parquet")
    p.add_argument("--output-dir", type=Path, default=TRAJ_DIR)
    p.add_argument("--pre-hours", type=int, default=24)
    p.add_argument("--post-hours", type=int, default=48)
    return p.parse_args()


def filter_window(part: pd.DataFrame, cohort: pd.DataFrame, time_col: str, key: str) -> pd.DataFrame:
    index_map = cohort.set_index(key)["t0"]
    part["t0"] = part[key].map(index_map)
    part[time_col] = pd.to_datetime(part[time_col], errors="coerce")
    part["t_hour_exact"] = (part[time_col] - part["t0"]).dt.total_seconds() / 3600
    return part


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_parquet(args.cohort)
    cohort["t0"] = pd.to_datetime(cohort["t0"])
    subject_ids = set(cohort["subject_id"].astype(int))
    stay_ids = set(cohort["stay_id"].astype(int))

    lab_parts = []
    for chunk in pd.read_csv(
        args.mimic_root / "hosp" / "labevents.csv.gz",
        usecols=["subject_id", "itemid", "charttime", "valuenum"],
        chunksize=2_000_000,
    ):
        part = chunk[
            chunk["subject_id"].isin(subject_ids)
            & chunk["itemid"].isin(LAB_ITEMS)
            & chunk["valuenum"].notna()
        ].copy()
        if part.empty:
            continue
        part = filter_window(part, cohort, "charttime", "subject_id")
        part = part[part["t_hour_exact"].between(-args.pre_hours, args.post_hours, inclusive="both")]
        if len(part):
            part["var_name"] = part["itemid"].map(LAB_ITEMS)
            lab_parts.append(part[["subject_id", "t_hour_exact", "var_name", "valuenum"]])

    vital_parts = []
    for chunk in pd.read_csv(
        args.mimic_root / "icu" / "chartevents.csv.gz",
        usecols=["subject_id", "stay_id", "itemid", "charttime", "valuenum"],
        chunksize=2_000_000,
    ):
        part = chunk[
            chunk["stay_id"].isin(stay_ids)
            & chunk["itemid"].isin(VITAL_ITEMS)
            & chunk["valuenum"].notna()
        ].copy()
        if part.empty:
            continue
        part = filter_window(part, cohort, "charttime", "stay_id")
        part = part[part["t_hour_exact"].between(-args.pre_hours, args.post_hours, inclusive="both")]
        if len(part):
            part["var_name"] = part["itemid"].map(VITAL_ITEMS)
            vital_parts.append(part[["subject_id", "t_hour_exact", "var_name", "valuenum"]])

    observations = pd.concat(lab_parts + vital_parts, ignore_index=True).rename(columns={"valuenum": "value"})
    observations["in_range"] = False
    for name, (low, high) in RANGES.items():
        mask = observations["var_name"].eq(name)
        observations.loc[mask, "in_range"] = observations.loc[mask, "value"].between(low, high)
    raw_n = len(observations)
    outlier_report = (
        observations.groupby("var_name").agg(
            raw_rows=("value", "size"), in_range_rows=("in_range", "sum")
        ).reset_index()
    )
    outlier_report["excluded_fraction"] = 1 - outlier_report["in_range_rows"] / outlier_report["raw_rows"]
    observations = observations[observations["in_range"]].copy()
    observations["t_hour"] = np.floor(observations["t_hour_exact"]).astype(int)
    hourly = (
        observations.groupby(["subject_id", "t_hour", "var_name"], as_index=False)["value"]
        .median()
        .sort_values(["subject_id", "t_hour", "var_name"])
    )

    n_total = len(cohort)
    coverage = hourly.groupby("var_name").agg(
        patients=("subject_id", "nunique"), rows=("value", "size")
    )
    repeat = hourly.groupby(["var_name", "subject_id"])["t_hour"].nunique().groupby("var_name")
    coverage["patient_coverage"] = coverage["patients"] / n_total
    coverage["median_hours_per_measured_patient"] = repeat.median()
    coverage["p25_hours_per_measured_patient"] = repeat.quantile(0.25)
    pre = hourly[hourly["t_hour"] < 0].groupby("var_name")["subject_id"].nunique()
    post = hourly[hourly["t_hour"] >= 0].groupby("var_name")["subject_id"].nunique()
    coverage["pre_t0_coverage"] = pre / n_total
    coverage["post_t0_coverage"] = post / n_total
    coverage = coverage.reset_index().sort_values("patient_coverage", ascending=False)

    patient_quality = hourly.groupby("subject_id").agg(
        n_hours=("t_hour", "nunique"), n_variables=("var_name", "nunique"), n_values=("value", "size")
    ).reset_index()
    patient_quality["has_pre_t0"] = patient_quality["subject_id"].isin(
        hourly.loc[hourly["t_hour"] < 0, "subject_id"]
    )
    patient_quality["has_post_t0"] = patient_quality["subject_id"].isin(
        hourly.loc[hourly["t_hour"] >= 0, "subject_id"]
    )

    hourly.to_parquet(args.output_dir / "observations_hourly_pre24_post48.parquet", index=False)
    coverage.to_csv(args.output_dir / "candidate_variable_coverage.csv", index=False)
    patient_quality.to_csv(args.output_dir / "patient_observation_quality.csv", index=False)
    outlier_report.to_csv(args.output_dir / "outlier_filter_report.csv", index=False)
    metadata = {
        "cohort_path": str(args.cohort), "cohort_n": n_total,
        "window_hours": [-args.pre_hours, args.post_hours],
        "candidate_variables": list(RANGES), "raw_candidate_rows": raw_n,
        "hourly_rows": len(hourly), "patients_with_any_observation": int(hourly["subject_id"].nunique()),
        "aggregation": "median per patient-hour-variable", "ranges": RANGES,
    }
    (args.output_dir / "trajectory_extraction_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(coverage.to_string(index=False))
    print("\nPatient quality:\n", patient_quality.describe().to_string())


if __name__ == "__main__":
    main()
