"""Fig. 3e-g source tables (aggregate values only).

  baseline_comparison.csv     Fig. 3e: performance.csv and method_qc.csv of evaluate_baselines.py
  roc_crossfit_curves.json    Fig. 3f,g: ROC curves of the cross-fitted outcome models (crossfit_comparison.py)
Usage: python experiments/mimic_iv/figure_sources.py  -> results/mimic_iv/figure_sources/
"""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from common import BASELINES, CROSSFIT, RESULTS

OUT = RESULTS / "figure_sources"
OUT.mkdir(parents=True, exist_ok=True)

# Fig. 3e
perf = pd.read_csv(BASELINES / "outcome_cv" / "performance.csv")
qc = pd.read_csv(BASELINES / "outcome_cv" / "method_qc.csv").set_index("method")
t = perf.rename(columns={"c_index": "cindex", "c_index_ci_low": "cindex_lcl", "c_index_ci_high": "cindex_ucl",
                         "auc_ci_low": "auc_lcl", "auc_ci_high": "auc_ucl"})
t["status"] = t.method.eq("Age + sex").map({True: "REFERENCE_ONLY", False: "INCLUDED"})
t["k"] = t.method.map(qc.k_observed)
for c in ["cluster_sizes", "min_cluster_n", "min_cluster_fraction", "collapse", "convergence_warning"]:
    t[c] = t.method.map(qc[c])
t["small_cluster_flag"] = t.min_cluster_fraction.lt(0.05)
t["cv_folds"] = 5
t["outcome"] = "death after T0+48h landmark through T0+28d"
t.to_csv(OUT / "baseline_comparison.csv", index=False)

# Fig. 3f,g
cf = pd.read_csv(CROSSFIT / "comparison" / "oof_predictions.csv")
curves = {}
for key in ["age_sex", "age_sex_baseline_sofa", "age_sex_baseline_sofa_nodetc_crossfit", "age_sex_lcmm",
            "age_sex_lcmm_nodetc_crossfit"]:
    fpr, tpr, _ = roc_curve(cf.event, cf["prob__" + key])
    curves[key] = {"fpr": [round(v, 6) for v in fpr.tolist()], "tpr": [round(v, 6) for v in tpr.tolist()], "auc": float(roc_auc_score(cf.event, cf["prob__" + key]))}
(OUT / "roc_crossfit_curves.json").write_text(json.dumps({"n": len(cf), "deaths": int(cf.event.sum()), "curves": curves}))
print(t[["method", "cindex", "auc", "auc_lcl", "auc_ucl"]].round(3).to_string(index=False))
print({k: round(v["auc"], 3) for k, v in curves.items()})
