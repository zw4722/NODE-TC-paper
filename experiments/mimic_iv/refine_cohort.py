"""Primary cohort: first suspected-infection event per patient after removing surveillance cultures, non-systemic
antimicrobials and elective admissions; t0 within 24 h of ICU admission.
Usage: python experiments/mimic_iv/refine_cohort.py --mimic-root /path/to/mimic-iv-3.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import COHORT_DIR


SURVEILLANCE_SPECIMENS = {"MRSA SCREEN", "Staph aureus swab", "SEROLOGY/BLOOD"}
NON_SYSTEMIC_ROUTES = {"NU", "IN", "TP", "OU", "OS", "OD", "AU", "AS", "AD"}
ELECTIVE_ADMISSIONS = {"ELECTIVE", "SURGICAL SAME DAY ADMISSION"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-root", type=Path, required=True)
    p.add_argument("--input-dir", type=Path, default=COHORT_DIR)
    return p.parse_args()


def add_metadata(events: pd.DataFrame, mimic: Path) -> pd.DataFrame:
    stays = pd.read_csv(mimic / "icu" / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    patients = pd.read_csv(mimic / "hosp" / "patients.csv.gz", parse_dates=["dod"])
    admissions = pd.read_csv(
        mimic / "hosp" / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )
    stays = stays.merge(patients, on="subject_id", how="left", validate="many_to_one")
    stays = stays.merge(admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one")
    existing = set(events.columns)
    metadata = [c for c in stays.columns if c not in existing or c in {"subject_id", "hadm_id", "stay_id"}]
    return events.merge(
        stays[metadata], on=["subject_id", "hadm_id", "stay_id"], how="left", validate="one_to_one"
    )


def outcomes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["death_time"] = pd.to_datetime(df["deathtime"], errors="coerce").fillna(
        pd.to_datetime(df["dod"], errors="coerce")
    )
    df["days_to_death"] = (df["death_time"] - df["t0"]).dt.total_seconds() / 86400
    df["death_28d"] = df["days_to_death"].between(0, 28, inclusive="both").astype(int)
    df["hospital_death"] = df["hospital_expire_flag"].fillna(0).astype(int)
    landmark = df["t0"] + pd.Timedelta(hours=48)
    df["alive_in_hospital_at_48h"] = (
        (df["dischtime"] > landmark) & (df["death_time"].isna() | (df["death_time"] > landmark))
    ).astype(int)
    return df


def select_first(events: pd.DataFrame, mimic: Path) -> pd.DataFrame:
    selected = events.sort_values(["subject_id", "t0", "starttime", "drug"]).drop_duplicates("subject_id")
    return outcomes(add_metadata(selected, mimic))


def main() -> None:
    args = parse_args()
    events = pd.read_parquet(args.input_dir / "suspected_infection_pairs.parquet")
    events = events[events["hours_t0_from_icu"].between(-24, 24, inclusive="both")].copy()
    drug = events["drug"].fillna("").str.lower()
    primary_events = events[
        ~events["specimen"].isin(SURVEILLANCE_SPECIMENS)
        & ~events["route"].isin(NON_SYSTEMIC_ROUTES)
        & ~drug.str.contains("ointment|cream|gel|topical", regex=True)
    ].copy()
    primary = select_first(primary_events, args.mimic_root)
    primary = primary[~primary["admission_type"].isin(ELECTIVE_ADMISSIONS)].copy()
    primary.to_parquet(args.input_dir / "cohort_primary_clean.parquet", index=False)
    definitions = {
        "surveillance_specimens": sorted(SURVEILLANCE_SPECIMENS),
        "non_systemic_routes": sorted(NON_SYSTEMIC_ROUTES),
        "drug_text": "ointment|cream|gel|topical",
        "elective_admissions": sorted(ELECTIVE_ADMISSIONS),
    }
    (args.input_dir / "cohort_definitions.json").write_text(json.dumps(definitions, indent=2), encoding="utf-8")
    print({"n": len(primary), "death_28d": round(float(primary["death_28d"].mean()), 4),
           "landmark_48h_n": int(primary["alive_in_hospital_at_48h"].sum())})


if __name__ == "__main__":
    main()
