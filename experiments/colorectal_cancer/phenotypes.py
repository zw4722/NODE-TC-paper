"""Phenotypes of the colorectal cancer K = 3 fit: names, trajectories and baseline characteristics.

Clusters are named by crude mortality (SPR < GMR < ERN). t = 0 is the pre-operative value (results of the year before
surgery moved to the day of surgery, prepare_data.py); after surgery, values are summarised in 3-month bins in year 1
and 6-month bins in years 2-3 as per-patient bin medians, then as 10 % winsorised group means +/- 1.96 SEM.

Writes to results/crc/phenotypes/ (aggregate values only):
  cluster_to_phenotype.json           fit cluster -> phenotype
  trajectories_four_markers.json      Fig. 4b: CEA, serum albumin, prealbumin and red blood cell count (bins with n >= 5)
  trajectory_aggregate_all_bins.csv   Extended Data Fig. 5: all 14 variables, all bins
  baseline_summary.json               clinical characteristics and pre-operative values by phenotype (Results)
Usage: python experiments/colorectal_cancer/phenotypes.py
"""
import json

import numpy as np
import pandas as pd

from common import ENGLISH, PHENOTYPE_ORDER, UNITS, PHENOTYPES, labels, read_long, read_surv

EDGES = np.array([0, .25, .5, .75, 1.0, 1.5, 2.0, 2.5, 3.0])
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2
TABLE_ORDER = ["CEA", "CA242", "CA125", "血清白蛋白", "总蛋白", "白球比", "前白蛋白", "胆碱酯酶", "红细胞", "红细胞平均体积",
               "平均血小板体积", "中性粒细胞绝对值", "乳酸脱氢酶", "尿素"]
FOUR = ["CEA", "血清白蛋白", "前白蛋白", "红细胞"]
CLINICAL = [("Age", "Age", "numeric", None), ("Sex", "Male", "categorical", "Male"),
            ("AJCC_8th_ed_Stage", "AJCC stage I", "categorical", "I"),
            ("AJCC_8th_ed_Stage", "AJCC stage II", "categorical", "II"),
            ("AJCC_8th_ed_Stage", "AJCC stage III", "categorical", "III"),
            ("Primary_site", "Rectal primary", "categorical", "Rectum"),
            ("Adjuvant_chemotherapy", "Adjuvant chemotherapy", "categorical", "Yes")]


def add_bins(d):
    d = d.copy()
    post = d.t > 0
    d["bin"] = 0.0
    d.loc[post, "bin"] = CENTRES[np.clip(np.searchsorted(EDGES, d.loc[post, "t"], side="left") - 1, 0, len(CENTRES) - 1)]
    return d


def winsor_mean(s, frac=.10):
    s = s.dropna()
    if len(s) < 5:
        return s.mean(), (s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan), len(s)
    w = s.clip(*s.quantile([frac, 1 - frac]))
    return w.mean(), w.std(ddof=1) / np.sqrt(len(w)), len(w)


def stats(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return {"n": 0, "median": None, "q1": None, "q3": None}
    return {"n": len(s), "median": float(s.median()), "q1": float(s.quantile(.25)), "q3": float(s.quantile(.75))}


def four_markers(lab, long):
    d = add_bins(long[long.var_name.isin(FOUR)].merge(lab[["patient_id", "risk"]], on="patient_id"))
    pp = d.groupby(["patient_id", "risk", "bin", "var_name"], observed=True).value.median().reset_index()
    cluster_of = lab.groupby("risk").cluster.first()
    n_group = lab.risk.value_counts()
    out = []
    for mk in FOUR:
        series = []
        for r in (0, 1, 2):
            pts = []
            for b, grp in pp[(pp.var_name == mk) & (pp.risk == r)].groupby("bin"):
                m, se, n = winsor_mean(grp.value)
                if n >= 5:
                    pts.append(dict(year=float(b), mean=float(m), lo=float(m - 1.96 * se), hi=float(m + 1.96 * se),
                                    n=int(n)))
            series.append(dict(cluster=int(cluster_of[r]), abbr=PHENOTYPE_ORDER[r], n=int(n_group[r]), points=pts))
        out.append(dict(marker=mk, log_scale=mk == "CEA", series=series))
    return out


def all_bins(lab, long):
    d = add_bins(long[long.value.notna()].merge(lab[["patient_id", "phenotype"]], on="patient_id",
                                                validate="many_to_one"))
    pp = d.groupby(["patient_id", "phenotype", "bin", "var_name"], observed=True).value.median().reset_index()
    rows = []
    for (f, a, t), g in pp.groupby(["var_name", "phenotype", "bin"], observed=True):
        s = g.value.dropna()
        n = len(s)
        w = s.clip(*s.quantile([.1, .9]).tolist()) if n >= 5 else s
        sem = float(w.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        rows.append({"variable": f, "group": a, "bin_year": t, "month": 12 * t, "n": n, "mean": float(w.mean()),
                     "se": sem, "lo": float(w.mean() - 1.96 * sem), "hi": float(w.mean() + 1.96 * sem)})
    return pd.DataFrame(rows)


def baseline_summary(lab, long):
    size = lab.phenotype.value_counts()
    d = lab.merge(read_surv(), on="patient_id", how="left", validate="one_to_one")
    groups = {"Overall": d, **{a: d[d.phenotype.eq(a)] for a in PHENOTYPE_ORDER}}
    clinical = []
    for col, title, kind, value in CLINICAL:
        r = {"variable": col, "title": title, "kind": kind, "groups": {}}
        for name, g in groups.items():
            if kind == "numeric":
                r["groups"][name] = stats(g[col])
            else:
                valid = g[col].notna()
                n, k = int(valid.sum()), int(g[col].eq(value).sum())
                r["groups"][name] = {"n_valid": n, "n": k, "percent": 100 * k / n if n else None,
                                     "missing": int((~valid).sum())}
        clinical.append(r)
    pre = long[long.value.notna() & long.t.eq(0)].merge(lab[["patient_id", "phenotype"]], on="patient_id")
    pre = pre.groupby(["patient_id", "phenotype", "var_name"], observed=True).value.median().reset_index()
    markers = []
    for f in TABLE_ORDER:
        r = {"variable": f, "english": ENGLISH[f], "unit": UNITS[f],
             "groups": {"Overall": stats(pre.loc[pre.var_name.eq(f), "value"])}}
        for a in PHENOTYPE_ORDER:
            s = stats(pre.loc[pre.var_name.eq(f) & pre.phenotype.eq(a), "value"])
            s["coverage"] = s["n"] / int(size[a])
            r["groups"][a] = s
        markers.append(r)
    return {"n": len(lab), "groups": {a: int(size[a]) for a in PHENOTYPE_ORDER}, "clinical": clinical,
            "markers": markers, "baseline_definition": "patient median of the pre-operative values at t = 0"}


if __name__ == "__main__":
    PHENOTYPES.mkdir(parents=True, exist_ok=True)
    lab = labels()
    long = read_long()
    long = long[long.patient_id.isin(set(lab.patient_id))]
    mapping = lab.groupby("cluster").phenotype.first()
    (PHENOTYPES / "cluster_to_phenotype.json").write_text(json.dumps({str(k): v for k, v in mapping.items()}))
    (PHENOTYPES / "trajectories_four_markers.json").write_text(
        json.dumps(four_markers(lab, long), ensure_ascii=False, indent=1), encoding="utf-8")
    all_bins(lab, long).to_csv(PHENOTYPES / "trajectory_aggregate_all_bins.csv", index=False, encoding="utf-8-sig")
    (PHENOTYPES / "baseline_summary.json").write_text(
        json.dumps(baseline_summary(lab, long), ensure_ascii=False, indent=2), encoding="utf-8")
    print("phenotype sizes", lab.phenotype.value_counts().to_dict(), "->", PHENOTYPES)
