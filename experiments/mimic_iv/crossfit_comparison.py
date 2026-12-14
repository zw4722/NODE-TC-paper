"""Cross-fitted outcome models of the SOFA comparison (Fig. 3f,g, Supplementary Note 2).

Common cohort: SOFA comparison patients with a last observed SOFA and an LCMM class. In each fold, logistic (28-day
death) and Cox models with age and sex plus baseline SOFA, last SOFA, the SOFA-LCMM class and/or the NODE-TC
phenotype are fitted to the other four folds and predict the held-out fold. The NODE-TC phenotype of a held-out
patient comes from the fold model fitted without that patient (crossfit.py); the LCMM classes come from one fit to the
common cohort. Increments use 1,000 paired bootstrap resamples of the pooled out-of-fold predictions.
Usage: python experiments/mimic_iv/crossfit_comparison.py  -> results/mimic_iv/crossfit/comparison/
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CROSSFIT, SOFA


def design(train: pd.DataFrame, test: pd.DataFrame, numeric, categorical):
    parts = []
    if numeric:
        parts.append(("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        parts.append(("categorical", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical))
    tx = ColumnTransformer(parts, verbose_feature_names_out=False)
    cols = numeric + categorical
    return tx.fit_transform(train[cols]), tx.transform(test[cols])


def fit_predict(train, test, numeric, categorical):
    xtr, xte = design(train, test, numeric, categorical)
    logistic = LogisticRegression(max_iter=5000, solver="lbfgs").fit(xtr, train.event)
    prob = logistic.predict_proba(xte)[:, 1]
    names = [f"x{i}" for i in range(xtr.shape[1])]
    ctr = pd.DataFrame(xtr, columns=names)
    ctr["duration"] = train.duration.to_numpy()
    ctr["event"] = train.event.to_numpy()
    cox = CoxPHFitter(penalizer=1e-6).fit(ctr, "duration", "event")
    risk = cox.predict_partial_hazard(pd.DataFrame(xte, columns=names)).to_numpy().ravel()
    return prob, risk


MODELS = {
    "age_sex": (["anchor_age", "male"], []),
    "age_sex_baseline_sofa": (["anchor_age", "male", "baseline_sofa_worst24h"], []),
    "age_sex_last_sofa": (["anchor_age", "male", "last_observed_sofa_72h"], []),
    "age_sex_lcmm": (["anchor_age", "male"], ["lcmm_cluster"]),
    "age_sex_nodetc_crossfit": (["anchor_age", "male"], ["node_fold_cluster"]),
    "age_sex_baseline_sofa_nodetc_crossfit": (["anchor_age", "male", "baseline_sofa_worst24h"], ["node_fold_cluster"]),
    "age_sex_last_sofa_nodetc_crossfit": (["anchor_age", "male", "last_observed_sofa_72h"], ["node_fold_cluster"]),
    "age_sex_lcmm_nodetc_crossfit": (["anchor_age", "male"], ["lcmm_cluster", "node_fold_cluster"]),
}


def labels(path):
    return pd.read_csv(path, usecols=["subject_id", "cluster"]).rename(columns={"cluster": "node_fold_cluster"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260923)
    a = p.parse_args()
    out = CROSSFIT / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(SOFA / "analysis_cohort.csv")[[
        "subject_id", "event", "duration", "anchor_age", "male", "baseline_sofa_worst24h"]]
    folds = pd.read_csv(CROSSFIT / "folds.csv")
    last = pd.read_csv(SOFA / "last_observed_sofa_72h.csv")[["subject_id", "last_observed_sofa_72h", "last_sofa_hour"]]
    lcmm = pd.read_csv(SOFA / "lcmm" / "selected_lcmm_membership.csv")[["subject_id", "display_rank"]].rename(
        columns={"display_rank": "lcmm_cluster"})
    base = cohort.merge(folds, on="subject_id", validate="one_to_one")
    base = base.merge(last, on="subject_id", validate="one_to_one")
    base = base.merge(lcmm, on="subject_id", validate="one_to_one")
    assert base.subject_id.is_unique and not base.isna().any().any()
    base.sort_values("subject_id").to_csv(out / "common_cohort.csv", index=False)

    all_test = []
    for fold in range(1, 6):
        tr = base.loc[base.fold != fold].merge(labels(CROSSFIT / f"fold_{fold}" / "fit" / "cluster_results.csv"),
                                               on="subject_id", validate="one_to_one")
        te = base.loc[base.fold == fold].merge(labels(CROSSFIT / f"fold_{fold}" / "test" / "cluster_results.csv"),
                                               on="subject_id", validate="one_to_one")
        assert len(tr) + len(te) == len(base)
        z = te[["subject_id", "fold", "event", "duration"]].copy()
        z["node_fold_cluster"] = te.node_fold_cluster.to_numpy()
        for name, (numeric, categorical) in MODELS.items():
            prob, risk = fit_predict(tr, te, numeric, categorical)
            z[f"prob__{name}"] = prob
            z[f"risk__{name}"] = risk
        all_test.append(z)
        print(f"fold {fold}: train={len(tr)} test={len(te)} events={int(te.event.sum())}", flush=True)

    pred = pd.concat(all_test, ignore_index=True).sort_values("subject_id")
    assert len(pred) == len(base) and pred.subject_id.nunique() == len(base)
    pred.to_csv(out / "oof_predictions.csv", index=False)

    # Use one shared set of patient-level bootstrap resamples for every model
    # and every paired comparison. This makes all interval estimates directly
    # reproducible and preserves pairing between nested models.
    rng = np.random.default_rng(a.seed)
    n = len(pred)
    bootstrap_indices = []
    while len(bootstrap_indices) < a.bootstrap:
        ix = rng.integers(0, n, n)
        y = pred.event.to_numpy()[ix]
        if y.min() != y.max():
            bootstrap_indices.append(ix)

    metrics = []
    for name in MODELS:
        auc = roc_auc_score(pred.event, pred[f"prob__{name}"])
        ci = concordance_index(pred.duration, -pred[f"risk__{name}"], pred.event)
        ba, bc = [], []
        for ix in bootstrap_indices:
            y = pred.event.to_numpy()[ix]
            ba.append(roc_auc_score(y, pred[f"prob__{name}"].to_numpy()[ix]))
            bc.append(concordance_index(pred.duration.to_numpy()[ix], -pred[f"risk__{name}"].to_numpy()[ix], y))
        metrics.append({"model": name, "n": len(pred), "events": int(pred.event.sum()),
                        "auc": auc, "auc_lcl": np.quantile(ba, .025), "auc_ucl": np.quantile(ba, .975),
                        "cindex": ci, "cindex_lcl": np.quantile(bc, .025), "cindex_ucl": np.quantile(bc, .975)})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "oof_metrics.csv", index=False)

    comparisons = [
        ("baseline_sofa_plus_nodetc", "age_sex_baseline_sofa", "age_sex_baseline_sofa_nodetc_crossfit"),
        ("last_sofa_plus_nodetc", "age_sex_last_sofa", "age_sex_last_sofa_nodetc_crossfit"),
        ("lcmm_plus_nodetc", "age_sex_lcmm", "age_sex_lcmm_nodetc_crossfit"),
    ]
    delta_rows = []
    boot_rows = []
    for label, base_name, ext_name in comparisons:
        vals_auc, vals_c = [], []
        for b, ix in enumerate(bootstrap_indices):
            y = pred.event.to_numpy()[ix]
            da = roc_auc_score(y, pred[f"prob__{ext_name}"].to_numpy()[ix]) - roc_auc_score(y, pred[f"prob__{base_name}"].to_numpy()[ix])
            dc = concordance_index(pred.duration.to_numpy()[ix], -pred[f"risk__{ext_name}"].to_numpy()[ix], y) - concordance_index(pred.duration.to_numpy()[ix], -pred[f"risk__{base_name}"].to_numpy()[ix], y)
            vals_auc.append(da); vals_c.append(dc)
            boot_rows.append({"comparison": label, "replicate": b, "delta_auc": da, "delta_cindex": dc})
        mb = metrics.set_index("model")
        da = mb.loc[ext_name, "auc"] - mb.loc[base_name, "auc"]
        dc = mb.loc[ext_name, "cindex"] - mb.loc[base_name, "cindex"]
        delta_rows.append({
            "comparison": label, "base_model": base_name, "extended_model": ext_name,
            "delta_auc": da, "delta_auc_lcl": np.quantile(vals_auc, .025), "delta_auc_ucl": np.quantile(vals_auc, .975),
            "delta_cindex": dc, "delta_cindex_lcl": np.quantile(vals_c, .025), "delta_cindex_ucl": np.quantile(vals_c, .975),
            "bootstrap_replicates": len(vals_auc),
        })
    pd.DataFrame(delta_rows).to_csv(out / "paired_bootstrap_deltas.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "paired_bootstrap_replicates.csv", index=False)

    print(metrics.to_string(index=False))
    print(pd.DataFrame(delta_rows).to_string(index=False))


if __name__ == "__main__":
    main()
