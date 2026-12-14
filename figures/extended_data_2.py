"""Extended Data Fig. 2: K scans (MIMIC-IV K = 2-10, colorectal cancer K = 2-6).

Inputs are model-level summaries only (one row per fitted K): observed-data log-likelihood, smallest-cluster
percentage and patient-level BIC (reported as a reference; not used for selection).
Inputs: results/mimic_iv/kscan/k_selection.csv, results/crc/kscan/k_selection.csv.
Output: results/figures/ED_Fig2.pdf, .png. Usage: python figures/extended_data_2.py
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import RESULTS, finish

mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": .6, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.width": .6, "ytick.major.width": .6,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
mi = pd.read_csv(RESULTS / "mimic_iv" / "kscan" / "k_selection.csv").query("k <= 10").sort_values("k")
cr = pd.read_csv(RESULTS / "crc" / "kscan" / "k_selection.csv").sort_values("num_clusters")
rows = [("MIMIC-IV (18,741 patients)", mi.k.to_numpy(int), mi.log_likelihood.to_numpy(), mi.min_cluster_pct.to_numpy(),
         mi.bic_patient.to_numpy(), 4),
        ("Colorectal cancer (3,314 patients)", cr.num_clusters.to_numpy(int), cr.log_likelihood.to_numpy(),
         cr.min_cluster_fraction.to_numpy() * 100, cr.patient_level_bic.to_numpy(), 3)]

MM = 1 / 25.4
FW, FH = 183, 108
fig = plt.figure(figsize=(FW * MM, FH * MM))
COL = "#0072B2"
letters = iter("abcdef")
for r, (name, k, ll, pct, bic, ksel) in enumerate(rows):
    top = 14 + r * 50
    fig.text(4 / FW, 1 - (top - 7) / FH, name, fontsize=7.5, fontweight="bold", va="bottom")
    for c, (y, lab, scale) in enumerate([(ll, r"Log-likelihood ($\times10^5$)", 1e5),
                                         (pct, "Smallest cluster (%)", 1),
                                         (bic, r"BIC ($\times10^6$), reference", 1e6)]):
        ax = fig.add_axes([(16 + c * 59) / FW, 1 - (top + 30) / FH, 42 / FW, 30 / FH])
        yy = y / scale
        ax.plot(k, yy, "o-", color=COL, ms=2.6, lw=1.0)
        i = int(np.where(k == ksel)[0][0])
        ax.axvline(ksel, color=".6", ls=(0, (3, 2)), lw=.6, zorder=0)
        ax.plot(ksel, yy[i], "o", ms=4.2, mfc="white", mec="black", mew=.8, zorder=5)
        ax.set_xticks(k)
        ax.set_xlabel("Number of clusters, $K$", labelpad=1.5)
        ax.set_ylabel(lab, labelpad=2)
        fig.text((6 + c * 59) / FW, 1 - (top - 1.5) / FH, next(letters), fontsize=8, fontweight="bold", va="bottom")
finish(fig, "ED_Fig2")
