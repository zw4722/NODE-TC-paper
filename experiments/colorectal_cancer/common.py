"""Paths, variables and helpers shared by the colorectal cancer scripts.

The source tables are not public (see the Data availability statement). They are expected under
``$NODE_TC_DATA/crc/raw`` (default ``data/crc/raw``):

  long_combine.csv  one row per laboratory result: 住院号 (hospital number), 测量日期 (measurement date),
                    var_name (variable name, Chinese; English names in configs/crc_variables.json), value
  surv_all.csv      one row per patient: 住院号, 手术日期 (date of surgery), Age, Sex, AJCC_8th_ed_Stage,
                    Primary_site, Adjuvant_chemotherapy, Death, Survival_Time (months from surgery), ...

Derived patient-level tables are written to ``$NODE_TC_DATA/crc`` and model fits and analysis outputs to
``$NODE_TC_RESULTS/crc`` (default ``results/crc``). Neither directory is tracked.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NODE_TC_DATA", REPO / "data")) / "crc"
RESULTS = Path(os.environ.get("NODE_TC_RESULTS", REPO / "results")) / "crc"

RAW_LONG = DATA / "raw" / "long_combine.csv"
SURV = DATA / "raw" / "surv_all.csv"
LONG_CLEANED = DATA / "long_cleaned.csv"
LONG = DATA / "long_preop0.csv"            # model input: cleaned, pre-operative values moved to the day of surgery

KSCAN = RESULTS / "kscan"
FIT = KSCAN / "k3"                          # reported K = 3 fit
PHENOTYPES = RESULTS / "phenotypes"
FIELDS = RESULTS / "vector_fields"
SURVIVAL = RESULTS / "survival"
BASELINES = RESULTS / "baselines"

ID, MEASURE_DATE, SURGERY_DATE = "住院号", "测量日期", "手术日期"
_VARS = json.loads((REPO / "configs" / "crc_variables.json").read_text(encoding="utf-8"))
VARIABLES = [v["name"] for v in _VARS]      # order of the model input
ENGLISH = {v["name"]: v["english"] for v in _VARS}
UNITS = {v["name"]: v["unit"] for v in _VARS}
LOG_VARS = {"CEA", "CA242", "CA125"}

WINDOW = (0.0, 3.0)                         # years after surgery
LANDMARK = 36.0                             # months after surgery
PHENOTYPE_ORDER = ["SPR", "GMR", "ERN"]     # rising crude mortality
ADJ_NUM, ADJ_CAT = ["Age"], ["Sex", "AJCC_8th_ed_Stage"]


def read_surv() -> pd.DataFrame:
    s = pd.read_csv(SURV, low_memory=False).rename(columns={ID: "patient_id"})
    s["patient_id"] = s.patient_id.astype(str).str.strip()
    s[SURGERY_DATE] = pd.to_datetime(s[SURGERY_DATE], errors="coerce")
    return s


def read_long(variables=None, path=LONG) -> pd.DataFrame:
    """Results of the given variables (default all 14) inside the 0-3 year window, with t in years after surgery
    (days / 365, as in the model input). Values that are not numbers are kept as NaN."""
    variables = VARIABLES if variables is None else variables
    d = pd.read_csv(path, low_memory=False).rename(columns={ID: "patient_id"})
    d["patient_id"] = d.patient_id.astype(str).str.strip()
    d = d[d.var_name.isin(variables)].copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    surgery = read_surv().set_index("patient_id")[SURGERY_DATE]
    d["t"] = (pd.to_datetime(d[MEASURE_DATE], errors="coerce") - d.patient_id.map(surgery)).dt.days / 365.0
    return d[d.t.between(*WINDOW)]


def labels(fit: Path = FIT) -> pd.DataFrame:
    """Cluster labels of a fit with the phenotype of each cluster (clusters ordered by crude mortality)."""
    lab = pd.read_csv(fit / "cluster_results.csv", usecols=["patient_id", "cluster", "death", "survival_time"])
    lab["patient_id"] = lab.patient_id.astype(str).str.strip()
    order = lab.groupby("cluster").death.mean().sort_values().index
    lab["risk"] = lab.cluster.map({c: i for i, c in enumerate(order)})
    lab["phenotype"] = lab.risk.map(dict(enumerate(PHENOTYPE_ORDER)))
    return lab


def cohort_ids(fit: Path = FIT) -> list[str]:
    """Patients of the clustering cohort (3,314), sorted."""
    return sorted(labels(fit).patient_id.unique())


def load_model(fit: Path = FIT):
    """Fitted model with its decoder as a matrix: (model, D, b, variables, means, stds). With latent dimension equal to
    the number of variables the decoder is the identity."""
    from node_tc import NODETrajectoryCluster
    scaler = pd.read_csv(fit / "obs_scaler.csv").set_index("var_name")
    model = NODETrajectoryCluster.load_model(fit / "model.pt", device="cpu").model_.eval()
    n = len(scaler)
    if isinstance(model.decoder, torch.nn.Identity):
        D, b = torch.eye(n), torch.zeros(n)
    else:
        D, b = model.decoder.weight.detach(), model.decoder.bias.detach()
    return (model, D, b, list(scaler.index), scaler["mean"].to_numpy(np.float32),
            scaler["std"].to_numpy(np.float32))


def landmark_cohort(fit: Path = FIT) -> pd.DataFrame:
    """Patients alive and in follow-up at 36 months after surgery, with age, sex and AJCC stage; survival_time is
    counted from the landmark. Rows in the order of cohort_ids()."""
    lab = labels(fit)
    surv = read_surv()
    d = (lab.merge(surv[["patient_id"] + ADJ_NUM + ADJ_CAT], on="patient_id", how="left")
         .set_index("patient_id").loc[cohort_ids(fit)])
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
    d = d.dropna(subset=["survival_time", "death"] + ADJ_NUM + ADJ_CAT)
    d = d[d.survival_time > LANDMARK].copy()
    d["survival_time"] -= LANDMARK
    return d


def clinical_design(d: pd.DataFrame) -> pd.DataFrame:
    """Age, sex and AJCC stage (indicator coding, first level as reference)."""
    return pd.concat([d[ADJ_NUM]] + [pd.get_dummies(d[c], prefix=c, drop_first=True).astype(float)
                                     for c in ADJ_CAT], axis=1)
