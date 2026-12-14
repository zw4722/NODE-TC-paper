"""Numbers of Table 1, Supplementary Note 1 and Supplementary Table S2 from the simulation result table.

Mean ARI and NMI by method, overall and by factor level; paired difference NODE-TC - GBMTM averaged within each seed,
with a 95% CI from the t distribution with the ten seeds as blocks; condition means over the ten datasets of each
condition; conditions in which GBMTM had the higher mean ARI.
Usage (from the repository root):
  python experiments/simulation/summary_numbers.py [results/simulation/runs_long.csv] [results/simulation/summary_numbers.json]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

ORDER = ["NODE-TC", "GBMTM", "Grid-HMM", "PACE k-means", "DTW k-means", "PACE-GMM", "HMM mixture"]
BASE = ORDER[1:]
FAC = [("visits", ["2-3", "3-5", "4-8"]), ("obs_dim", [5, 10, 20]), ("noise", [0.1, 0.3, 0.5]), ("k", [3, 4, 5]),
       ("missing", [0.1, 0.3])]

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/simulation/runs_long.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/simulation/summary_numbers.json"
d = pd.read_csv(SRC)
d["m"] = d.method
n_tasks = d.task.nunique()
if set(d.m) != set(ORDER) or not d.groupby("m").size().eq(n_tasks).all():
    raise ValueError("the result table must contain every method on every dataset")
key = ["task", "seed", "visits", "missing", "noise", "k", "obs_dim"]
ari = d.pivot_table(index=key, columns="m", values="ari").reset_index()
nmi = d.pivot_table(index=key, columns="m", values="nmi").reset_index()
npc = d.pivot_table(index=key, columns="m", values="n_pred_clusters").reset_index()


def ci(sub, col="NODE-TC", ref="GBMTM"):
    s = (sub[col] - sub[ref]).groupby(sub.seed).mean()
    m, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
    h = stats.t.ppf(.975, len(s) - 1) * se
    return [round(m, 3), round(m - h, 3), round(m + h, 3)]


out = {"table_S1": [], "nmi_diff": {}}
for f, levels in FAC + [("all", ["All"])]:
    for lv in levels:
        sub = ari if f == "all" else ari[ari[f] == lv]
        row = {"factor": f, "level": str(lv), "n": len(sub)}
        row.update({m: round(sub[m].mean(), 3) for m in ORDER})
        row["diff"] = ci(sub)
        row["nodetc_best"] = bool(sub[ORDER].mean().idxmax() == "NODE-TC")
        row["gbmtm_best_baseline"] = bool(sub[BASE].mean().idxmax() == "GBMTM")
        out["table_S1"].append(row)
        nsub = nmi if f == "all" else nmi[nmi[f] == lv]
        out["nmi_diff"][f"{f}={lv}"] = ci(nsub)
# visits x noise
out["visits_noise"] = {f"{v}|{n}": round(ari[(ari.visits == v) & (ari.noise == n)]["NODE-TC"].mean(), 3)
                       for v in ["2-3", "3-5", "4-8"] for n in [0.1, 0.3, 0.5]}
cond = ["visits", "missing", "noise", "k", "obs_dim"]
cm = ari.groupby(cond)[ORDER].mean()
out["cond_min"] = [list(map(str, cm["NODE-TC"].idxmin())), round(cm["NODE-TC"].min(), 3)]
out["cond_max"] = [list(map(str, cm["NODE-TC"].idxmax())), round(cm["NODE-TC"].max(), 3)]
out["n_cond_gbmtm_best_baseline"] = int((cm[BASE].idxmax(axis=1) == "GBMTM").sum())
out["n_cond_nodetc_best"] = int((cm[ORDER].idxmax(axis=1) == "NODE-TC").sum())
out["cond_best_counts"] = cm[ORDER].idxmax(axis=1).value_counts().to_dict()
out["pct_datasets_gt_gbmtm"] = round(100 * (ari["NODE-TC"] > ari["GBMTM"]).mean(), 1)
out["pct_datasets_gt_all6"] = round(100 * (ari["NODE-TC"] > ari[BASE].max(axis=1)).mean(), 1)
# conditions with negative mean paired difference (CI over the 10 datasets of the condition, by t)
neg = []
for c, sub in ari.groupby(cond):
    x = sub["NODE-TC"] - sub["GBMTM"]
    if x.mean() < 0:
        h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        neg.append([list(map(str, c)), round(x.mean(), 3), round(x.mean() - h, 3), round(x.mean() + h, 3)])
out["negative_conditions"] = sorted(neg, key=lambda r: r[1])
out["n_negative"] = len(neg)
out["n_negative_ci_excl0"] = int(sum(r[3] < 0 for r in neg))
neg_df = pd.DataFrame([dict(zip(cond, r[0])) for r in neg])
out["negative_by_factor"] = {f: neg_df[f].value_counts().to_dict() for f in cond} if len(neg) else {}
# empty clusters
out["fewer_clusters"] = {m: int((npc[m] < npc.k).sum()) for m in ORDER if m in npc}   # NaN rows not counted
if "NODE-TC" in npc:
    out["fewer_clusters_k"] = npc[npc["NODE-TC"] < npc.k].k.value_counts().to_dict()
js = json.dumps(out, indent=1, default=str)
with open(OUT, "w") as f:
    f.write(js)
t = pd.DataFrame(out["table_S1"])
print(t.to_string(index=False))
for k, v in out.items():
    if k not in ("table_S1",):
        print(k, v)
