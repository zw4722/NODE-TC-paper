"""Outcome comparison of NODE-TC and the baseline clusterings, K = 4 (Fig. 3e, Supplementary Table S5).

Cohort: the fitted patients alive at the t0 + 48 h landmark (17,861 of 18,741); outcome: death after the landmark and by day 28.
For each method, a Cox model (penalizer 1e-5) and a class-balanced logistic model with age, sex and the cluster label
are fitted in fivefold cross-validation (stratified by the outcome, seed 20260825; age and sex median-imputed and
standardised within the training folds). C-index and AUC are computed on the pooled out-of-fold predictions; 95 %
intervals and the differences between methods use 1,000 paired patient bootstrap resamples.
Usage: python experiments/mimic_iv/evaluate_baselines.py  -> results/mimic_iv/baselines/outcome_cv/
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning as CoxConvergenceWarning
from lifelines.utils import concordance_index
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning as SklearnConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import BASELINES, FIT, FOLD_SEED

BASE_METHOD, NODE_METHOD = "Age + sex", "NODE-TC"
METHODS = {
    NODE_METHOD: FIT / "cluster_results.csv",
    "Summary-feature KMeans": BASELINES / "summary_kmeans" / "cluster_results.csv",
    "Summary-feature GMM": BASELINES / "summary_gmm" / "cluster_results.csv",
    "DTW-KMeans": BASELINES / "dtw_kmeans" / "cluster_results.csv",
    "MFPCA-KMeans": BASELINES / "mfpca_kmeans" / "cluster_results.csv",
    "MFPCA-GMM": BASELINES / "mfpca_gmm" / "cluster_results.csv",
}


def landmark_cohort(path):
    node = pd.read_csv(path)
    node["subject_id"] = node.subject_id.astype("int64").astype(str)
    days = pd.to_numeric(node.days_to_death, errors="coerce")
    keep = days.isna() | days.gt(2)
    cohort = node.loc[keep, ["subject_id", "anchor_age", "gender", "death_28d", "days_to_death"]].reset_index(drop=True)
    cohort["event"] = (node.death_28d[keep].eq(1) & days[keep].gt(2)).to_numpy(dtype=int)
    cohort["duration"] = np.where(cohort.event.eq(1), days[keep].to_numpy() - 2.0, 26.0)
    cohort["male"] = cohort.gender.astype(str).str.upper().map({"M": 1.0, "F": 0.0})
    return cohort


def load_labels(path, cohort):
    source = pd.read_csv(path)
    labels = pd.Series(source.cluster.to_numpy(), index=source.subject_id.astype("int64").astype(str))
    labels = labels.reindex(cohort.subject_id)
    if labels.isna().any():
        raise ValueError(f"{path}: labels missing for {int(labels.isna().sum())} patients")
    labels = labels.astype(str).to_numpy()
    sizes = pd.Series(labels).value_counts().sort_index()
    qc = {"k_observed": len(sizes), "cluster_sizes": json.dumps(sizes.to_dict(), sort_keys=True),
          "min_cluster_n": int(sizes.min()), "min_cluster_fraction": float(sizes.min() / len(labels)),
          "collapse": bool(len(sizes) != 4)}
    return labels, qc


def cv_fit(cohort, labels, folds, seed):
    data = cohort[["anchor_age", "male"]].copy()
    if labels is not None:
        data["label"] = labels
    events, duration = cohort.event.to_numpy(), cohort.duration.to_numpy()
    risk, probability = np.full(len(data), np.nan), np.full(len(data), np.nan)
    fold_rows, convergence_warning = [], False
    for fold, (train_idx, test_idx) in enumerate(folds, 1):
        transforms = [("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["anchor_age", "male"])]
        if labels is not None:
            encoder = OneHotEncoder(categories=[sorted(set(labels))], drop="first", handle_unknown="error",
                                    sparse_output=False)
            transforms.append(("cluster", encoder, ["label"]))
        pre = ColumnTransformer(transforms, remainder="drop")
        xtr = pre.fit_transform(data.iloc[train_idx])
        xte = pre.transform(data.iloc[test_idx])
        names = [f"x{i}" for i in range(xtr.shape[1])]
        train_frame = pd.DataFrame(xtr, columns=names)
        train_frame["duration"], train_frame["event"] = duration[train_idx], events[train_idx]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cox = CoxPHFitter(penalizer=1e-5).fit(train_frame, duration_col="duration", event_col="event")
            risk[test_idx] = cox.predict_partial_hazard(pd.DataFrame(xte, columns=names)).to_numpy().ravel()
            lr = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed).fit(xtr, events[train_idx])
            probability[test_idx] = lr.predict_proba(xte)[:, 1]
        convergence_warning |= any(issubclass(w.category, (CoxConvergenceWarning, SklearnConvergenceWarning))
                                   for w in caught)
        fold_rows.append({"c_index": concordance_index(duration[test_idx], -risk[test_idx], events[test_idx]),
                          "auc": roc_auc_score(events[test_idx], probability[test_idx])})
    return risk, probability, fold_rows, convergence_warning


def bootstrap(cohort, predictions, repeats, seed):
    rng = np.random.default_rng(seed)
    y, t = cohort.event.to_numpy(), cohort.duration.to_numpy()
    samples = {m: np.full((repeats, 2), np.nan) for m in predictions}
    for b in range(repeats):
        idx = rng.integers(0, len(y), size=len(y))
        if np.unique(y[idx]).size == 2:
            for m, (risk, prob) in predictions.items():
                samples[m][b] = [concordance_index(t[idx], -risk[idx], y[idx]), roc_auc_score(y[idx], prob[idx])]
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=FOLD_SEED)
    a = p.parse_args()
    out = BASELINES / "outcome_cv"
    out.mkdir(parents=True, exist_ok=True)
    cohort = landmark_cohort(METHODS[NODE_METHOD])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=a.seed).split(cohort, cohort.event))
    predictions, qc_rows = {}, []
    for method in [BASE_METHOD] + list(METHODS):
        qc = {"method": method, "n": len(cohort), "events": int(cohort.event.sum())}
        labels = None
        if method == BASE_METHOD:
            qc.update(k_observed=0, collapse=False)
        else:
            labels, label_qc = load_labels(METHODS[method], cohort)
            qc.update(label_qc)
        risk, prob, fold_rows, conv = cv_fit(cohort, labels, folds, a.seed)
        qc.update(convergence_warning=conv, c_index=concordance_index(cohort.duration, -risk, cohort.event),
                  auc=roc_auc_score(cohort.event, prob), mean_fold_c_index=float(np.mean([r["c_index"] for r in fold_rows])),
                  mean_fold_auc=float(np.mean([r["auc"] for r in fold_rows])))
        predictions[method] = (risk, prob)
        qc_rows.append(qc)
        print(method, round(qc["c_index"], 4), round(qc["auc"], 4), flush=True)
    pd.DataFrame(qc_rows).to_csv(out / "method_qc.csv", index=False)

    samples = bootstrap(cohort, predictions, a.bootstrap, a.seed)
    qc = {r["method"]: r for r in qc_rows}
    performance, deltas = [], []
    for method in predictions:
        row = {k: qc[method][k] for k in ["method", "n", "events", "c_index", "auc", "mean_fold_c_index", "mean_fold_auc"]}
        for j, metric in enumerate(["c_index", "auc"]):
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.nanquantile(samples[method][:, j], [.025, .975])
        row["bootstrap_valid"] = int(np.isfinite(samples[method]).all(axis=1).sum())
        performance.append(row)
        for reference in [NODE_METHOD, BASE_METHOD]:
            if method == reference:
                continue
            for j, metric in enumerate(["c_index", "auc"]):
                values = samples[method][:, j] - samples[reference][:, j]
                lo, hi = np.nanquantile(values, [.025, .975])
                deltas.append({"method": method, "reference": reference, "metric": metric,
                               "delta": qc[method][metric] - qc[reference][metric], "ci_low": lo, "ci_high": hi})
    pd.DataFrame(performance).to_csv(out / "performance.csv", index=False)
    pd.DataFrame(deltas).to_csv(out / "paired_deltas.csv", index=False)
    print(pd.DataFrame(performance).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
