"""Paths, variables and endpoint definitions shared by the MIMIC-IV scripts.

Patient-level derived data are written under ``$NODE_TC_DATA/mimic_iv`` (default ``data/mimic_iv``) and model fits and
analysis outputs under ``$NODE_TC_RESULTS/mimic_iv`` (default ``results/mimic_iv``). Neither directory is tracked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NODE_TC_DATA", REPO / "data")) / "mimic_iv"
RESULTS = Path(os.environ.get("NODE_TC_RESULTS", REPO / "results")) / "mimic_iv"

COHORT_DIR = DATA / "cohort"
TRAJ_DIR = DATA / "trajectories"
COHORT = DATA / "modeling" / "cohort_modeling_all.parquet"           # 18,741 patients
OBSERVATIONS = TRAJ_DIR / "observations_hourly_pre24_post48.parquet"
SOFA_DB = DATA / "sofa" / "official_sofa_cohort.duckdb"
BASELINE_SOFA = DATA / "sofa" / "baseline_sofa_official_preT0.csv"
CHARLSON = DATA / "charlson_flags.csv"

FIT = RESULTS / "kscan" / "k4"                                      # reported K = 4 fit
PHENOTYPES = RESULTS / "phenotypes"
SOFA = RESULTS / "sofa"
CROSSFIT = RESULTS / "crossfit"
BASELINES = RESULTS / "baselines"

VARIABLES = json.loads((REPO / "configs" / "mimic_iv_variables.json").read_text())
VARIABLES_JSON = REPO / "configs" / "mimic_iv_variables.json"

# Fit clusters are coded 0, 3, 1, 2 in order of falling 28-day landmark mortality; the codes are the colour slots of
# Fig. 3 and the phenotypes are named after them.
CODE_ORDER = [0, 3, 1, 2]
PHENOTYPE = {0: "MSD", 3: "CRS", 1: "RD", 2: "RPP"}
PHENOTYPE_ORDER = ["MSD", "CRS", "RD", "RPP"]

FOLD_SEED = 20260825          # fivefold outcome cross-validation


def landmark(d: pd.DataFrame) -> pd.DataFrame:
    """Patients alive at t0 + 48 h; event = death after the landmark and by day 28; follow-up 0-26 days."""
    days = pd.to_numeric(d.days_to_death, errors="coerce")
    keep = days.isna() | days.gt(2)
    d = d[keep].copy()
    days = days[keep]
    d["event"] = (d.death_28d.eq(1) & days.gt(2)).astype(int)
    d["duration"] = np.where(d.event.eq(1), days - 2, 26.).clip(1 / 24, 26)
    return d


def fit_to_code() -> dict[int, int]:
    """Fit cluster -> colour code of the reported fit (written by phenotypes.py)."""
    meta = json.loads((PHENOTYPES / "labels_meta.json").read_text())
    return {int(k): v for k, v in meta["fit_cluster_to_code"].items()}
