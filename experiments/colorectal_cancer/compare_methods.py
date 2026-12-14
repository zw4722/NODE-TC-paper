"""Prediction of death after the 36-month landmark by each method's clusters (Fig. 4f, Supplementary Table S8).

Patients alive and in follow-up 36 months after surgery; follow-up from the landmark, so no clustering input lies in
the outcome window. For each method a Cox model of age, sex, AJCC stage and the method's clusters (and one of the
clusters alone) is fitted; Harrell's C-index and the 24-month time-dependent AUC (cumulative/dynamic, inverse
probability of censoring weights) are computed with 95 % CIs from 1,000 patient-level bootstrap resamples. Differences
of NODE-TC from each baseline method and from the clinical model use the same resamples (paired); P values of the
differences from the baseline methods are Holm-adjusted over the five methods.

Writes to results/crc/baselines/: comparison_landmark36.csv (one row per method), comparison_clinical_model.json
(clinical model alone and NODE-TC minus clinical model).
Usage: python experiments/colorectal_cancer/compare_methods.py
"""
import json
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from lifelines.utils import concordance_index

from common import BASELINES, FIT, clinical_design, labels, landmark_cohort

warnings.filterwarnings("ignore")
N_BOOT, HORIZON = 1000, 24
METHODS = ["NODE-TC", "MFPCA-GMM", "GBMTM", "Summary-GMM", "Summary-KMeans", "DTW-KMeans"]
DISPLAY = {"NODE-TC": "NODE-TC", "MFPCA-GMM": "MFPCA-GMM (sparse PACE)", "GBMTM": "GBMTM",
           "Summary-GMM": "Summary-feature GMM", "Summary-KMeans": "Summary-feature k-means",
           "DTW-KMeans": "DTW k-means"}


def cox_fit(data, duration="survival_time", event="death"):
    """Cox model with an L2 penalty of 0.01. lifelines only warns when Newton-Raphson does not converge; such fits are
    repeated with a smaller step."""
    for opts in ({}, {"step_size": .25, "max_steps": 2000}):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cph = CoxPHFitter(penalizer=.01).fit(data, duration_col=duration, event_col=event,
                                                     fit_options=opts or None)
        except (ConvergenceError, np.linalg.LinAlgError):
            continue
        if not any("converge" in str(w.message) for w in caught) and np.all(np.isfinite(cph.params_)):
            return cph
    raise ConvergenceError(f"Cox model did not converge (covariates: {', '.join(data.columns)})")


def cluster_design(lab, index):
    """Cluster indicators with the largest cluster as reference."""
    s = pd.Series(np.asarray(lab), index=index)
    ref = s.value_counts().idxmax()
    cats = [ref] + [c for c in sorted(s.unique()) if c != ref]
    X = pd.get_dummies(pd.Categorical(s, categories=cats), prefix="cl", drop_first=True).astype(float)
    X.index = index
    return X


def ipcw_auc(t, e, risk, horizon):
    """Cumulative/dynamic AUC at the horizon with inverse probability of censoring weights (Uno et al.): cases died by
    the horizon, controls still at risk after it; ties in risk count one half."""
    case = (t <= horizon) & (e == 1)
    ctrl = t > horizon
    if not case.any() or not ctrl.any():
        return np.nan
    km_c = KaplanMeierFitter().fit(t, 1 - e)
    w = 1.0 / np.clip(km_c.survival_function_at_times(t[case] - 1e-6).to_numpy(), 1e-6, None)
    rc = np.sort(risk[ctrl])
    lo = np.searchsorted(rc, risk[case], side="left")
    hi = np.searchsorted(rc, risk[case], side="right")
    return float(np.sum(w * (lo + .5 * (hi - lo))) / (w.sum() * ctrl.sum()))


def holm(p):
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def read_labels():
    lab = {"NODE-TC": dict(zip(*labels(FIT)[["patient_id", "cluster"]].to_numpy().T))}
    for fn in ("labels_r.csv", "labels_python.csv"):
        d = pd.read_csv(BASELINES / fn, dtype={"patient_id": str})
        for m, g in d.groupby("method"):
            lab[m] = dict(zip(g.patient_id, g.label))
    return lab


def paired(boot, point, a, b):
    """Difference a - b with percentile CI and two-sided bootstrap P value, for the C-index and the AUC."""
    diff = boot[a] - boot[b]
    out = {}
    for j, name in enumerate(["c", f"auc{HORIZON}"]):
        dv = diff[:, j][np.isfinite(diff[:, j])]
        out.update({f"d_{name}": point[a][j] - point[b][j], f"d_{name}_lo": np.percentile(dv, 2.5),
                    f"d_{name}_hi": np.percentile(dv, 97.5),
                    f"d_{name}_p": max(2 * min((dv <= 0).mean(), (dv >= 0).mean()), 1 / N_BOOT)})
    return out


def main():
    d = landmark_cohort()
    lab = read_labels()
    t, e = d.survival_time.to_numpy(float), d.death.to_numpy(int)
    ev = d[["survival_time", "death"]]
    C = clinical_design(d)
    risk = {"base": cox_fit(pd.concat([C, ev], axis=1)).predict_partial_hazard(C).to_numpy()}
    alone = {}
    for m in METHODS:
        X = cluster_design([lab[m][p] for p in d.index], d.index)
        full = cox_fit(pd.concat([C, X, ev], axis=1))
        risk[m] = full.predict_partial_hazard(pd.concat([C, X], axis=1)).to_numpy()
        o = cox_fit(pd.concat([X, ev], axis=1))
        alone[m] = concordance_index(t, -o.predict_partial_hazard(X).to_numpy(), e)

    def score(r, tt, ee):
        return np.array([concordance_index(tt, -r, ee), ipcw_auc(tt, ee, r, HORIZON)])

    keys = ["base"] + METHODS
    point = {k: score(risk[k], t, e) for k in keys}
    rng = np.random.default_rng(0)
    boot = {k: [] for k in keys}
    for _ in range(N_BOOT):
        b = rng.integers(0, len(t), len(t))
        for k in keys:
            boot[k].append(score(risk[k][b], t[b], e[b]))
    boot = {k: np.asarray(v) for k, v in boot.items()}
    ci = {k: np.nanpercentile(boot[k], [2.5, 97.5], axis=0) for k in keys}

    rows = []
    for m in METHODS:
        sizes = pd.Series(lab[m]).value_counts()
        row = {"method": m, "display": DISPLAY[m], "sizes": "/".join(str(v) for v in sizes.sort_values(ascending=False)),
               "min_frac": sizes.min() / sizes.sum(), "c_only": alone[m],
               "c": point[m][0], "c_lo": ci[m][0, 0], "c_hi": ci[m][1, 0], "dc_base": point[m][0] - point["base"][0],
               f"auc{HORIZON}": point[m][1], f"auc{HORIZON}_lo": ci[m][0, 1], f"auc{HORIZON}_hi": ci[m][1, 1]}
        if m != "NODE-TC":
            row.update(paired(boot, point, "NODE-TC", m))
        rows.append(row)
    tab = pd.DataFrame(rows)
    for name in ["c", f"auc{HORIZON}"]:
        ok = tab[f"d_{name}_p"].notna()
        tab.loc[ok, f"d_{name}_p_holm"] = holm(tab.loc[ok, f"d_{name}_p"].to_numpy())
    BASELINES.mkdir(parents=True, exist_ok=True)
    tab.to_csv(BASELINES / "comparison_landmark36.csv", index=False, encoding="utf-8-sig")

    clinical = {"n": len(t), "events": int(e.sum()), "c": point["base"][0], "c_lo": ci["base"][0, 0],
                "c_hi": ci["base"][1, 0], f"auc{HORIZON}": point["base"][1], f"auc{HORIZON}_lo": ci["base"][0, 1],
                f"auc{HORIZON}_hi": ci["base"][1, 1], "nodetc_minus_clinical": paired(boot, point, "NODE-TC", "base")}
    (BASELINES / "comparison_clinical_model.json").write_text(json.dumps(clinical, indent=1, default=float))
    print(tab[["method", "sizes", "c", f"auc{HORIZON}", f"d_auc{HORIZON}", f"d_auc{HORIZON}_p_holm"]].round(3)
          .to_string(index=False))


if __name__ == "__main__":
    main()
