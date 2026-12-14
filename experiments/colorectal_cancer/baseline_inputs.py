"""Inputs of the baseline methods for the colorectal cancer cohort (3,314 patients, 14 variables, 0-3 years).

Each method gets the input it is designed for:
  panel_monthly_na.csv  MFPCA-GMM (sparse PACE): one column per variable and month (t = 0, then months 1-36),
                        per-patient medians, months without a measurement left missing
  gbmt_long.csv         GBMTM: one row per patient and measurement day on the original time axis (years), values of
                        the same day averaged, variables not measured that day left missing
  summary_features.csv  summary-feature k-means and GMM: per variable mean, slope (least squares on time), last value,
                        minimum and maximum of the patient's measurements; a feature that cannot be computed (no
                        measurement, or one measurement for the slope) is set to the cohort median
In these three, values are z-scored per variable over all measurements in the window.
  panel_wide.csv        DTW k-means, which needs complete regular series: 16 time points (t = 0, then 15 equal bins
                        over (0, 3] years), per-patient bin medians, linear interpolation within patient, remaining
                        gaps set to the bin mean, z-scored per variable

Writes these patient-level tables to results/crc/baselines/inputs/ (not for sharing) and the observed shares to
inputs_meta.json. Usage: python experiments/colorectal_cancer/baseline_inputs.py
"""
import json

import numpy as np
import pandas as pd

from common import BASELINES, VARIABLES, cohort_ids, read_long

OUT = BASELINES / "inputs"
N_MONTH = 36
T_MAX, N_POST = 3.0, 15


def regular_panel(pids, d):
    width = T_MAX / N_POST
    d = d.copy()
    d["bin"] = np.where(d.t <= 0, 0, np.clip(np.ceil(d.t / width), 1, N_POST)).astype(int)
    grid = d.groupby(["patient_id", "var_name", "bin"]).value.median().reset_index()
    pidx = {p: i for i, p in enumerate(pids)}
    fidx = {f: j for j, f in enumerate(VARIABLES)}
    n_t, n_f = N_POST + 1, len(VARIABLES)
    X = np.full((len(pids), n_t, n_f), np.nan)
    X[grid.patient_id.map(pidx).to_numpy(), grid.bin.to_numpy(), grid.var_name.map(fidx).to_numpy()] = grid.value
    observed = float(np.isfinite(X).mean())
    for j in range(n_f):
        col = X[:, :, j]
        for i in range(col.shape[0]):
            ok = np.isfinite(col[i])
            if ok.sum() >= 2:
                col[i] = np.interp(np.arange(n_t), np.flatnonzero(ok), col[i, ok])
            elif ok.sum() == 1:
                col[i] = col[i, ok][0]
        bm = np.nanmean(col, axis=0)
        bm = np.where(np.isfinite(bm), bm, np.nanmean(col))
        bad = np.where(~np.isfinite(col))
        col[bad] = np.take(bm, bad[1])
        X[:, :, j] = (col - col.mean()) / (col.std() or 1.0)
    wide = pd.DataFrame(X.reshape(len(pids), -1), columns=[f"f{j}_b{b}" for b in range(n_t) for j in range(n_f)])
    wide.insert(0, "patient_id", pids)
    wide.to_csv(OUT / "panel_wide.csv", index=False)
    return observed


def monthly_panel(pids, d):
    d = d.copy()
    d["m"] = np.where(d.t <= 0, 0, np.clip(np.ceil(d.t * 12), 1, N_MONTH)).astype(int)
    g = d.groupby(["patient_id", "var_name", "m"]).z.median().reset_index()
    g["col"] = "f" + g.var_name.map({f: j for j, f in enumerate(VARIABLES)}).astype(str) + "_m" + g.m.astype(str)
    wide = g.pivot(index="patient_id", columns="col", values="z").reindex(pids)
    wide = wide.reindex(columns=[f"f{j}_m{m}" for m in range(N_MONTH + 1) for j in range(len(VARIABLES))])
    wide.index.name = "patient_id"
    wide.reset_index().to_csv(OUT / "panel_monthly_na.csv", index=False)
    return float(wide.notna().to_numpy().mean())


def gbmt_long(d):
    g = d.groupby(["patient_id", "t", "var_name"]).z.mean().reset_index()
    w = g.pivot_table(index=["patient_id", "t"], columns="var_name", values="z").reset_index()
    w = w[["patient_id", "t"] + VARIABLES]
    w.columns = ["patient_id", "t"] + [f"v{j + 1}" for j in range(len(VARIABLES))]
    w.to_csv(OUT / "gbmt_long.csv", index=False)
    return len(w), float(w.iloc[:, 2:].notna().to_numpy().mean())


def summary_features(pids, d):
    rows = []
    for (p, f), g in d.groupby(["patient_id", "var_name"]):
        g = g.groupby("t").z.mean()
        t, z = g.index.to_numpy(), g.to_numpy()
        slope = np.polyfit(t, z, 1)[0] if len(t) >= 2 and np.ptp(t) > 0 else np.nan
        rows.append({"patient_id": p, "var": f, "mean": z.mean(), "slope": slope, "last": z[-1], "min": z.min(),
                     "max": z.max()})
    s = pd.DataFrame(rows).pivot(index="patient_id", columns="var")
    s.columns = [f"{stat}_{f}" for stat, f in s.columns]
    s = s.reindex(pids)
    missing = float(s.isna().to_numpy().mean())
    s = s.fillna(s.median())
    s.index.name = "patient_id"
    s.reset_index().to_csv(OUT / "summary_features.csv", index=False)
    return missing


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pids = cohort_ids()
    d = read_long()
    d = d[d.patient_id.isin(set(pids)) & d.value.notna()].copy()
    meta = {"n_patients": len(pids), "regular_panel_observed_share": round(regular_panel(pids, d), 4)}
    stats = d.groupby("var_name").value.agg(["mean", "std"])
    d["z"] = (d.value - d.var_name.map(stats["mean"])) / d.var_name.map(stats["std"])
    meta["monthly_panel_observed_share"] = round(monthly_panel(pids, d), 4)
    meta["gbmt_rows"], share = gbmt_long(d)
    meta["gbmt_cells_observed_share"] = round(share, 4)
    meta["summary_features_filled_share"] = round(summary_features(pids, d), 4)
    (OUT / "inputs_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)
