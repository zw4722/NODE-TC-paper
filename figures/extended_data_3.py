"""Extended Data Fig. 3: observed trajectories of all 24 MIMIC-IV variables by phenotype.

Plots the saved cluster-level summary (6-h patient-bin medians, 10% winsorized cluster means, +/-1.96 s.e.)
written by experiments/mimic_iv/phenotypes.py).
Inputs: results/mimic_iv/phenotypes/trajectory_statistics.csv and labels_meta.json.
Output: results/figures/ED_Fig3.pdf, .png. Usage: python figures/extended_data_3.py
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from style import RESULTS, finish

mpl.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                     "xtick.labelsize": 5.7, "ytick.labelsize": 5.7, "axes.linewidth": .55, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.major.width": .55, "ytick.major.width": .55,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
A = pd.read_csv(RESULTS / "mimic_iv" / "phenotypes" / "trajectory_statistics.csv")
N = {int(k): v for k, v in json.loads((RESULTS / "mimic_iv" / "phenotypes" / "labels_meta.json").read_text())["full_n_by_code"].items()}
ORDER = [0, 3, 1, 2]
COLORS = {0: "#0072B2", 3: "#CC79A7", 1: "#D55E00", 2: "#009E73"}
NAMES = {0: "Multisystem dysfunction (MSD)", 3: "Cardiorespiratory stress-dominant (CRS)", 1: "Renal dysfunction-dominant (RD)", 2: "Relatively preserved physiological function (RPP)"}
PANELS = [  # grouped by organ system, roughly in the order the Results describe them
    ("Lactate", "Lactate (mmol/L)"), ("AnionGap", "Anion gap (mmol/L)"), ("pH", "pH"),
    ("Bicarbonate", "Bicarbonate (mmol/L)"),
    ("BUN", "BUN (mg/dL)"), ("Creatinine", "Creatinine (mg/dL)"), ("Potassium", "Potassium (mmol/L)"),
    ("Sodium", "Sodium (mmol/L)"),
    ("Chloride", "Chloride (mmol/L)"), ("Albumin", "Albumin (g/dL)"), ("AST", "AST (U/L)"), ("ALT", "ALT (U/L)"),
    ("Bilirubin_Total", "Total bilirubin (mg/dL)"), ("INR", "INR"), ("PTT", "PTT (s)"),
    ("Platelet", "Platelets ($10^9$/L)"),
    ("Hemoglobin", "Hemoglobin (g/dL)"), ("WBC", "WBC ($10^9$/L)"), ("Lymphocytes", "Lymphocytes (%)"),
    ("SpO2", "SpO$_2$ (%)"),
    ("HeartRate", "Heart rate (beats/min)"), ("RespRate", "Respiratory rate (breaths/min)"),
    ("SBP", "SBP (mmHg)"), ("DBP", "DBP (mmHg)")]
LOG = {"AST", "ALT", "Bilirubin_Total"}
assert set(A.var_name) == {p[0] for p in PANELS}

MM = 1 / 25.4
FW, FH = 183, 214
fig = plt.figure(figsize=(FW * MM, FH * MM))
for i, (var, title) in enumerate(PANELS):
    r, c = divmod(i, 4)
    ax = fig.add_axes([(14 + c * 44.5) / FW, 1 - (24 + r * 31.5 + 21) / FH, 33 / FW, 21 / FH])
    for cl in ORDER:
        z = A[A.cluster.eq(cl) & A.var_name.eq(var)].sort_values("hour")
        ax.fill_between(z.hour, z.lo, z.hi, color=COLORS[cl], alpha=.15, lw=0, zorder=1)
        ax.plot(z.hour, z["mean"], color=COLORS[cl], lw=.9, zorder=3)
        sp = z.coverage.lt(.30)
        ax.scatter(z.hour[sp], z["mean"][sp], s=5, facecolors="white", edgecolors=COLORS[cl], linewidths=.45, zorder=4)
    if var in LOG:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5) if var == "Bilirubin_Total" else (1,)))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    else:
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
    ax.axvline(0, color=".55", ls=(0, (3, 2)), lw=.5, zorder=0)
    ax.set_xlim(-24, 48)
    ax.set_xticks([-24, 0, 24, 48])
    ax.set_title(title, pad=2.5)
    if r == 5:
        ax.set_xlabel("Hours relative to $t_0$", labelpad=1)
handles = [Line2D([0], [0], color=COLORS[k], lw=1.4, label=f"{NAMES[k]}; $n$ = {N[k]:,}") for k in ORDER]
handles.append(Line2D([0], [0], marker="o", color=".35", mfc="white", lw=0, ms=3, label="Patient coverage < 30%"))
fig.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(10 / FW, 1 - 1.5 / FH), frameon=False,
           fontsize=6.3, columnspacing=1.4, handlelength=1.6, labelspacing=.35)
finish(fig, "ED_Fig3")
