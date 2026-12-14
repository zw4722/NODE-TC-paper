"""Build the adult first-ICU suspected-infection cohort from MIMIC-IV CSVs.

The culture/antimicrobial pairing follows the MIT-LCP MIMIC concept:
* culture first -> antimicrobial within 72 hours;
* antimicrobial first -> culture within 24 hours;
* T0 is culture time in the first case and antimicrobial time in the second.

For this early-ICU study, antimicrobial starts are associated with a first ICU
stay when they occur from 24 h before through 24 h after ICU admission. The
final primary cohort also requires T0 to lie in that same admission-centered
window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


from common import COHORT_DIR

# antibiotic.sql of the MIT-LCP mimic-code repository (mimic-iv/concepts/medication/antibiotic.sql)
ANTIBIOTIC_SQL = Path(__file__).resolve().parent / "antibiotic_official.sql"


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=COHORT_DIR)
    p.add_argument("--antibiotic-sql", type=Path, default=ANTIBIOTIC_SQL)
    p.add_argument("--min-age", type=int, default=18)
    p.add_argument("--icu-window-hours", type=float, default=24.0)
    return p.parse_args()


def load_antibiotic_patterns(args: argparse.Namespace) -> tuple[list[str], str]:
    raw = args.antibiotic_sql.read_bytes()
    (args.output_dir / "antibiotic_definition.sql").write_bytes(raw)
    text = raw.decode("utf-8")
    patterns = sorted(set(re.findall(r"LIKE\s+'%([^']+)%'\s+THEN\s+1", text, flags=re.I)))
    if len(patterns) < 100:
        raise RuntimeError(f"Parsed only {len(patterns)} antibiotic patterns")
    return patterns, hashlib.sha256(raw).hexdigest()


def first_adult_icu(mimic: Path, min_age: int) -> pd.DataFrame:
    stays = pd.read_csv(mimic / "icu" / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    patients = pd.read_csv(mimic / "hosp" / "patients.csv.gz", parse_dates=["dod"])
    admissions = pd.read_csv(
        mimic / "hosp" / "admissions.csv.gz",
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )
    stays = stays.sort_values(["subject_id", "intime", "stay_id"]).drop_duplicates("subject_id")
    stays = stays.merge(patients, on="subject_id", how="left", validate="many_to_one")
    stays = stays.merge(admissions, on=["subject_id", "hadm_id"], how="left", validate="many_to_one")
    return stays[stays["anchor_age"] >= min_age].copy()


def extract_antimicrobials(
    mimic: Path, stays: pd.DataFrame, patterns: list[str], window_hours: float
) -> pd.DataFrame:
    hadm_ids = set(stays["hadm_id"].astype(int))
    keep = []
    regex = re.compile("|".join(re.escape(x) for x in sorted(patterns, key=len, reverse=True)), re.I)
    columns = ["subject_id", "hadm_id", "pharmacy_id", "starttime", "stoptime", "drug_type", "drug", "route"]
    excluded_routes = {"OU", "OS", "OD", "AU", "AS", "AD", "TP"}
    for chunk in pd.read_csv(
        mimic / "hosp" / "prescriptions.csv.gz", usecols=columns, chunksize=750_000
    ):
        part = chunk[chunk["hadm_id"].isin(hadm_ids)].copy()
        if part.empty:
            continue
        route = part["route"].fillna("").str.lower()
        drug = part["drug"].fillna("")
        valid = (
            part["drug_type"].ne("BASE")
            & ~part["route"].isin(excluded_routes)
            & ~route.str.contains("ear|eye", regex=True)
            & ~drug.str.lower().str.contains("cream|desensitization|ophth oint|gel", regex=True)
            & drug.str.contains(regex, na=False)
        )
        part = part[valid]
        if len(part):
            keep.append(part)
    abx = pd.concat(keep, ignore_index=True)
    abx["starttime"] = pd.to_datetime(abx["starttime"])
    abx["stoptime"] = pd.to_datetime(abx["stoptime"])
    stay_cols = stays[["subject_id", "hadm_id", "stay_id", "intime", "outtime"]]
    abx = abx.merge(stay_cols, on=["subject_id", "hadm_id"], how="inner", validate="many_to_one")
    delta = (abx["starttime"] - abx["intime"]).dt.total_seconds() / 3600
    abx = abx[delta.between(-window_hours, window_hours, inclusive="both")].copy()
    abx["hours_abx_from_icu"] = delta.loc[abx.index]
    abx = abx.sort_values(["subject_id", "starttime", "drug"]).reset_index(drop=True)
    abx["ab_id"] = np.arange(1, len(abx) + 1)
    return abx


def extract_cultures(mimic: Path, subject_ids: set[int]) -> pd.DataFrame:
    usecols = [
        "subject_id", "hadm_id", "micro_specimen_id", "chartdate", "charttime",
        "spec_type_desc", "org_itemid", "org_name",
    ]
    parts = []
    for chunk in pd.read_csv(
        mimic / "hosp" / "microbiologyevents.csv.gz", usecols=usecols, chunksize=750_000
    ):
        part = chunk[chunk["subject_id"].isin(subject_ids)].copy()
        if len(part):
            parts.append(part)
    micro = pd.concat(parts, ignore_index=True)
    micro["charttime"] = pd.to_datetime(micro["charttime"], errors="coerce")
    micro["chartdate"] = pd.to_datetime(micro["chartdate"], errors="coerce")
    micro["culture_time"] = micro["charttime"].fillna(micro["chartdate"])
    micro["positive_culture"] = (
        micro["org_name"].notna()
        & ~micro["org_itemid"].isin([90856, 90760])
        & ~micro["org_name"].fillna("").isin(["", "CANCELLED"])
    ).astype(int)
    return (
        micro.groupby("micro_specimen_id", as_index=False)
        .agg(
            subject_id=("subject_id", "max"),
            hadm_id=("hadm_id", "max"),
            culture_time=("culture_time", "max"),
            specimen=("spec_type_desc", "max"),
            positive_culture=("positive_culture", "max"),
        )
        .dropna(subset=["culture_time"])
        .sort_values(["subject_id", "culture_time", "positive_culture"], ascending=[True, True, False])
    )


def pair_events(abx: pd.DataFrame, cultures: pd.DataFrame) -> pd.DataFrame:
    culture_groups = {sid: g.reset_index(drop=True) for sid, g in cultures.groupby("subject_id")}
    records = []
    for sid, group in abx.groupby("subject_id", sort=False):
        culture = culture_groups.get(sid)
        if culture is None or culture.empty:
            continue
        times = culture["culture_time"].to_numpy(dtype="datetime64[ns]")
        for row in group.itertuples(index=False):
            at = np.datetime64(row.starttime)
            lower = at - np.timedelta64(72, "h")
            upper = at + np.timedelta64(24, "h")
            past_idx = np.searchsorted(times, lower, side="left")
            has_past = past_idx < len(times) and times[past_idx] < at
            if has_past:
                idx = past_idx
                pairing = "culture_then_antimicrobial"
                t0 = pd.Timestamp(times[idx])
            else:
                idx = np.searchsorted(times, at, side="right")
                if idx >= len(times) or times[idx] > upper:
                    continue
                pairing = "antimicrobial_then_culture"
                t0 = row.starttime
            c = culture.iloc[idx]
            record = row._asdict()
            record.update(
                culture_time=c["culture_time"],
                micro_specimen_id=int(c["micro_specimen_id"]),
                specimen=c["specimen"],
                positive_culture=int(c["positive_culture"]),
                pairing_direction=pairing,
                t0=t0,
            )
            records.append(record)
    return pd.DataFrame(records)


def main() -> None:
    args = args_parser()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patterns, sql_hash = load_antibiotic_patterns(args)
    stays = first_adult_icu(args.mimic_root, args.min_age)
    abx = extract_antimicrobials(args.mimic_root, stays, patterns, args.icu_window_hours)
    cultures = extract_cultures(args.mimic_root, set(abx["subject_id"].astype(int)))
    pairs = pair_events(abx, cultures)
    pairs["hours_t0_from_icu"] = (pairs["t0"] - pairs["intime"]).dt.total_seconds() / 3600
    primary_pairs = pairs[
        pairs["hours_t0_from_icu"].between(-args.icu_window_hours, args.icu_window_hours, inclusive="both")
    ].copy()
    cohort = (
        primary_pairs.sort_values(["subject_id", "t0", "antibiotic_time" if "antibiotic_time" in primary_pairs else "starttime"])
        .drop_duplicates("subject_id", keep="first")
        .copy()
    )
    metadata_cols = [c for c in stays.columns if c not in cohort.columns or c in {"subject_id", "hadm_id", "stay_id"}]
    cohort = cohort.merge(
        stays[metadata_cols],
        on=["subject_id", "hadm_id", "stay_id"],
        how="left",
        validate="one_to_one",
    )
    cohort["death_time"] = pd.to_datetime(cohort["deathtime"], errors="coerce").fillna(
        pd.to_datetime(cohort["dod"], errors="coerce")
    )
    cohort["days_to_death"] = (cohort["death_time"] - cohort["t0"]).dt.total_seconds() / 86400
    cohort["death_28d"] = cohort["days_to_death"].between(0, 28, inclusive="both").astype(int)
    cohort["hospital_death"] = cohort["hospital_expire_flag"].fillna(0).astype(int)
    cohort["alive_in_hospital_at_48h"] = (
        (cohort["dischtime"] > cohort["t0"] + pd.Timedelta(hours=48))
        & (cohort["death_time"].isna() | (cohort["death_time"] > cohort["t0"] + pd.Timedelta(hours=48)))
    ).astype(int)

    flow = [
        ("all_icu_stays", len(pd.read_csv(args.mimic_root / "icu" / "icustays.csv.gz", usecols=["stay_id"]))),
        ("adult_first_icu_stays", len(stays)),
        ("antimicrobial_starts_icu_minus24_plus24", len(abx)),
        ("paired_suspected_infection_events", len(pairs)),
        ("pairs_with_t0_icu_minus24_plus24", len(primary_pairs)),
        ("unique_patient_primary_cohort", len(cohort)),
        ("alive_in_hospital_at_t0_plus48", int(cohort["alive_in_hospital_at_48h"].sum())),
    ]
    pd.DataFrame(flow, columns=["step", "n"]).to_csv(args.output_dir / "cohort_flow.csv", index=False)
    abx.to_parquet(args.output_dir / "antimicrobial_events.parquet", index=False)
    cultures.to_parquet(args.output_dir / "culture_events.parquet", index=False)
    pairs.to_parquet(args.output_dir / "suspected_infection_pairs.parquet", index=False)
    cohort.to_parquet(args.output_dir / "cohort_primary.parquet", index=False)
    metadata = {
        "antibiotic_sql_sha256": sql_hash,
        "n_antibiotic_patterns": len(patterns),
        "min_age": args.min_age,
        "t0_icu_window_hours": [-args.icu_window_hours, args.icu_window_hours],
        "culture_then_antimicrobial_max_hours": 72,
        "antimicrobial_then_culture_max_hours": 24,
        "observation_window_hours": [-24, 48],
        "flow": dict(flow),
    }
    (args.output_dir / "cohort_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(flow, columns=["step", "n"]).to_string(index=False))
    print("\nT0 hours from ICU:\n", cohort["hours_t0_from_icu"].describe().to_string())
    print("\nPairing:\n", cohort["pairing_direction"].value_counts().to_string())


if __name__ == "__main__":
    main()
