"""Extended Data Fig. 5: observed trajectories of all 14 colorectal cancer variables by phenotype.

Plots the phenotype-level summary written by experiments/colorectal_cancer/phenotypes.py (patient-bin medians, 10%
winsorized phenotype means, +/-1.96 s.e., n per bin).
Inputs: results/crc/phenotypes/trajectory_aggregate_all_bins.csv, results/crc/survival/crc_landmark_survival.json
(phenotype sizes). Output: results/figures/ED_Fig5.pdf, .png. Usage: python figures/extended_data_5.py
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import RESULTS, finish

mpl.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                     "xtick.labelsize": 5.7, "ytick.labelsize": 5.7, "axes.linewidth": .55, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.major.width": .55, "ytick.major.width": .55,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
A = pd.read_csv(RESULTS / "crc" / "phenotypes" / "trajectory_aggregate_all_bins.csv")
n = json.loads((RESULTS / "crc" / "survival" / "crc_landmark_survival.json").read_text())["landmark36"]["cluster_sizes_full"]

ORDER = ["SPR", "GMR", "ERN"]
COLORS = {"SPR": "#009E73", "GMR": "#8E63B5", "ERN": "#A6114F"}
NAMES = {"SPR": f"Stable postoperative recovery (SPR; $n$ = {n['SPR']:,})",
         "GMR": f"Gradual marker rise (GMR; $n$ = {n['GMR']:,})",
         "ERN": f"Early rebound with nutritional decline (ERN; $n$ = {n['ERN']:,})"}
PANELS = [("CEA", "CEA (ng/mL)"), ("CA242", "CA242 (U/mL)"), ("CA125", "CA125 (U/mL)"),
          ("乳酸脱氢酶", "Lactate dehydrogenase (U/L)"),
          ("血清白蛋白", "Albumin (g/L)"), ("总蛋白", "Total protein (g/L)"), ("白球比", "Albumin/globulin ratio"),
          ("前白蛋白", "Prealbumin (mg/L)"),
          ("胆碱酯酶", "Cholinesterase (U/L)"), ("红细胞", "Red blood cell count ($10^{12}$/L)"),
          ("红细胞平均体积", "Mean corpuscular volume (fL)"), ("平均血小板体积", "Mean platelet volume (fL)"),
          ("中性粒细胞绝对值", "Neutrophil count ($10^9$/L)"), ("尿素", "Urea (mmol/L)")]
LOG = {"CEA", "CA242", "CA125"}
assert set(A.variable) == {p[0] for p in PANELS}

MM = 1 / 25.4
FW, FH = 183, 150
fig = plt.figure(figsize=(FW * MM, FH * MM))
for i, (var, title) in enumerate(PANELS):
    r, c = divmod(i, 4)
    ax = fig.add_axes([(14 + c * 44.5) / FW, 1 - (8 + r * 34 + 22) / FH, 33 / FW, 22 / FH])
    for g in ORDER:
        z = A[A.variable.eq(var) & A.group.eq(g)].sort_values("month")
        ax.fill_between(z.month, z.lo, z.hi, color=COLORS[g], alpha=.15, lw=0, zorder=1)
        ax.plot(z.month, z["mean"], color=COLORS[g], lw=.9, zorder=3)
        sp = z.n.lt(30)
        ax.scatter(z.month[sp], z["mean"][sp], s=5, facecolors="white", edgecolors=COLORS[g], linewidths=.45, zorder=4)
    if var in LOG:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5) if var == "CA125" else (1, 5)))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    else:
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.4g}"))
    ax.set_xlim(-2, 36)
    ax.set_xticks([0, 12, 24, 36])
    ax.set_title(title, pad=2.5)
    if i >= 10:
        ax.set_xlabel("Months after surgery", labelpad=1)
handles = [Line2D([0], [0], color=COLORS[g], lw=1.4, label=NAMES[g]) for g in ORDER]
handles.append(Line2D([0], [0], marker="o", color=".35", mfc="white", lw=0, ms=3, label="Fewer than 30 patients in bin"))
fig.legend(handles=handles, ncol=1, loc="upper left", bbox_to_anchor=(103 / FW, 1 - 112 / FH), frameon=False,
           fontsize=6.3, handlelength=1.6, labelspacing=.45)
finish(fig, "ED_Fig5")
