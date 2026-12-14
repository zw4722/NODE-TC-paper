"""Numbers reported in the paper, checked against the outputs in results/ (or $NODE_TC_RESULTS).

Each test is skipped when its input has not been produced. MIMIC-IV and colorectal cancer outputs need the
restricted data (see docs/mimic_iv.md and docs/colorectal_cancer.md).
Run: pytest tests/test_paper_results.py -v
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RESULTS = Path(os.environ.get("NODE_TC_RESULTS", Path(__file__).resolve().parents[1] / "results"))


def need(path):
    p = RESULTS / path
    if not p.exists():
        pytest.skip(f"{p} not found")
    return p


def crossing(k, loglik, min_share):
    """K at which the min-max normalised log-likelihood and smallest-cluster share cross (linear interpolation)."""
    k, ll, s = (np.asarray(v, float) for v in (k, loglik, min_share))
    lln = (ll - ll.min()) / (ll.max() - ll.min())
    sn = (s - s.min()) / (s.max() - s.min())
    d = sn - lln
    cross = [k[i] + d[i] / (d[i] - d[i + 1]) * (k[i + 1] - k[i]) for i in range(len(k) - 1) if d[i] * d[i + 1] < 0]
    assert len(cross) == 1, cross
    return cross[0]


# ---- simulation (Results "Simulation study", Table 1, Fig. 2)
def test_simulation_ari():
    s = json.loads(need("simulation/summary_numbers.json").read_text())
    row = next(r for r in s["table_S1"] if r["factor"] == "all")
    assert row["n"] == 1620
    assert round(row["NODE-TC"], 3) == 0.711
    assert round(row["GBMTM"], 3) == 0.624
    assert round(min(row[m] for m in ["Grid-HMM", "PACE k-means", "DTW k-means", "PACE-GMM", "HMM mixture"]), 3) == 0.343
    assert [round(v, 3) for v in row["diff"]] == [0.087, 0.066, 0.108]
    assert s["n_cond_nodetc_best"] == 158


# ---- MIMIC-IV (Results "Phenotypes in MIMIC-IV", Fig. 3)
def test_mimic_cohort_and_k():
    meta = json.loads(need("mimic_iv/phenotypes/labels_meta.json").read_text())
    assert sum(meta["full_n_by_code"].values()) == 18741
    ks = pd.read_csv(need("mimic_iv/kscan/k_selection.csv")).query("k <= 10").sort_values("k")
    assert round(crossing(ks.k, ks.log_likelihood, ks.min_cluster_pct), 2) == 3.79


def test_mimic_landmark_outcomes():
    o = json.loads(need("mimic_iv/outcomes.json").read_text())
    assert (o["n"], o["deaths"]) == (17861, 3099)
    assert [round(100 * o["groups"][g]["mort28"], 1) for g in ["MSD", "CRS", "RD", "RPP"]] == [32.0, 25.1, 13.5, 9.0]
    assert (o["cox_n"], o["cox_deaths"]) == (2501, 526)


def test_mimic_method_comparison():
    t = pd.read_csv(need("mimic_iv/figure_sources/baseline_comparison.csv")).set_index("method")
    assert (t.loc["NODE-TC", "n"], t.loc["NODE-TC", "events"]) == (17861, 3099)
    assert round(t.loc["Age + sex", "auc"], 3) == 0.623
    assert [round(t.loc["NODE-TC", c], 3) for c in ["auc", "auc_lcl", "auc_ucl"]] == [0.709, 0.700, 0.719]
    base = t.drop(index=["NODE-TC", "Age + sex"]).auc
    assert (round(base.min(), 3), round(base.max(), 3)) == (0.682, 0.702)


def test_mimic_crossfit_cohort():
    roc = json.loads(need("mimic_iv/figure_sources/roc_crossfit_curves.json").read_text())
    assert (roc["n"], roc["deaths"]) == (2487, 524)


# ---- colorectal cancer (Results "Phenotypes in colorectal cancer", Fig. 4)
def test_crc_k_selection():
    ks = pd.read_csv(need("crc/kscan/k_selection.csv")).sort_values("num_clusters")
    assert round(crossing(ks.num_clusters, ks.log_likelihood, ks.min_cluster_fraction), 2) == 3.14


def test_crc_phenotypes_and_landmark():
    lm = json.loads(need("crc/survival/crc_landmark_survival.json").read_text())["landmark36"]
    assert lm["cluster_sizes_full"] == {"SPR": 2069, "GMR": 1096, "ERN": 149}
    assert (lm["n"], lm["deaths"]) == (2751, 362)
    assert round(lm["median_followup_months"], 1) == 42.6
    assert {k: v["n"] for k, v in lm["by_group"].items()} == {"SPR": 1813, "GMR": 870, "ERN": 68}
    assert lm["km_survival_24m"] == {"SPR": 0.95, "GMR": 0.888, "ERN": 0.697}
    hr = lm["hr_adjusted_age_sex_ajcc"]
    assert [round(v, 2) for v in hr["GMR"][:3]] == [2.13, 1.70, 2.67]
    assert [round(v, 2) for v in hr["ERN"][:3]] == [5.89, 3.98, 8.73]


def test_crc_method_comparison():
    c = pd.read_csv(need("crc/baselines/comparison_landmark36.csv")).set_index("method")
    assert round(c.loc["NODE-TC", "auc24"], 3) == 0.703 and round(c.loc["NODE-TC", "c"], 3) == 0.683
    base = c.drop("NODE-TC")
    assert (round(base.auc24.min(), 3), round(base.auc24.max(), 3)) == (0.664, 0.703)
    assert (round(base.d_auc24.min(), 3), round(base.d_auc24.max(), 3)) == (0.000, 0.039)
    assert (base.d_auc24_p_holm > 0.05).all()
