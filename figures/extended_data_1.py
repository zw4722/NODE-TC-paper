"""Extended Data Fig. 1: ARI of all methods in each scenario of the simulation study.

Rows: a planned visits, b observation dimension D, c noise, d number of clusters K, e visit missingness.
Each panel: the seven methods over all datasets at that level (540 per level; 810 for missingness). Above each
panel: NODE-TC - GBMTM, mean of the 10 seed blocks with a 95 % t interval. Violins as in Fig. 2c.
Input: results/simulation/runs_long.csv. Output: results/figures/ED_Fig1.pdf, .png.
Usage: python figures/extended_data_1.py
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from style import METHOD_COLOR, METHOD_MARKER, MM, RESULTS, axes_mm, finish, setup

setup()
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})

d = pd.read_csv(RESULTS / "simulation" / "runs_long.csv")
d = d[d.method.isin(METHOD_COLOR)]
assert d.groupby("method").size().eq(1620).all(), "simulation results incomplete: expected 1,620 datasets per method"
COND = ["visits", "missing", "noise", "k", "obs_dim"]
w = d.pivot_table(index=["seed"] + COND, columns="method", values="ari").reset_index()

ORDER = ["NODE-TC", "GBMTM", "Grid-HMM", "PACE k-means", "DTW k-means", "PACE-GMM", "HMM mixture"]
COLOR = METHOD_COLOR


def seed_block(g):
    x = (g["NODE-TC"] - g["GBMTM"]).groupby(g.seed).mean().to_numpy()
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(.975, len(x) - 1) * se
    return m, m - h, m + h


def violin_full(ax, y, pos, color, width=.82, box_w=.2, cut=2.0):
    y = np.asarray(y, float)
    kde = stats.gaussian_kde(y, bw_method=.35)
    bw = np.sqrt(kde.covariance[0, 0])
    grid = np.linspace(y.min() - cut * bw, y.max() + cut * bw, 400)
    dens = kde(grid)
    dens = dens / dens.max() * width / 2
    ax.fill_betweenx(grid, pos - dens, pos + dens, facecolor=color, alpha=.35, edgecolor="none", zorder=1)
    ax.plot(pos - dens, grid, color=color, lw=.6, zorder=2)
    ax.plot(pos + dens, grid, color=color, lw=.6, zorder=2)
    ax.boxplot(y, positions=[pos], widths=box_w, patch_artist=True, showfliers=False, whis=1.5,
               boxprops=dict(facecolor="white", edgecolor="0.15", lw=.6),
               medianprops=dict(color="0.05", lw=1.0), whiskerprops=dict(color="0.15", lw=.6),
               capprops=dict(color="0.15", lw=.6), zorder=3)
    ax.plot(pos, y.mean(), marker="D", ms=2.4, mfc=color, mec="0.1", mew=.4, zorder=5)
    return grid.min(), grid.max()


ROWS = [("a", "Planned visits", "visits", ["2-3", "3-5", "4-8"], ["2–3 visits", "3–5 visits", "4–8 visits"]),
        ("b", r"Observation dimension $D$", "obs_dim", [5, 10, 20], [r"$D$ = 5", r"$D$ = 10", r"$D$ = 20"]),
        ("c", r"Measurement noise $\sigma_\varepsilon$ (signal-SD units)", "noise", [.1, .3, .5],
         [r"$\sigma_\varepsilon$ = 0.1", r"$\sigma_\varepsilon$ = 0.3", r"$\sigma_\varepsilon$ = 0.5"]),
        ("d", r"Number of clusters $K$", "k", [3, 4, 5], [r"$K$ = 3", r"$K$ = 4", r"$K$ = 5"]),
        ("e", r"Visit missingness $p_{\mathrm{miss}}$", "missing", [.1, .3],
         [r"$p_{\mathrm{miss}}$ = 0.1", r"$p_{\mathrm{miss}}$ = 0.3"])]

FW, FH = 183, 230
X0, PW, PG = 14, 50, 9
TOP, PH, PITCH = 18, 26, 43
fig = plt.figure(figsize=(FW * MM, FH * MM))
axes, ext = {}, [0, 1]
for r, (letter, rname, f, levels, titles) in enumerate(ROWS):
    y_top = TOP + r * PITCH
    fig.text((X0 - 10) / FW, 1 - (y_top - 10.5) / FH, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
    fig.text((X0 - 6) / FW, 1 - (y_top - 10.5) / FH, rname, fontsize=7, ha="left", va="bottom")
    for c, (lv, title) in enumerate(zip(levels, titles)):
        ax = axes_mm(fig, X0 + c * (PW + PG), y_top, PW, PH)
        sub = d[d[f] == lv]
        n = sub[sub.method == "NODE-TC"].shape[0]
        for i, m in enumerate(ORDER):
            lo, hi = violin_full(ax, sub[sub.method == m].ari, i, COLOR[m])
            ext = [min(ext[0], lo), max(ext[1], hi)]
        m_, lo_, hi_ = seed_block(w[w[f] == lv])
        ax.set_title(f"{title}  ({n:,} datasets)", fontsize=6.4, pad=10, loc="center")
        ax.text(.5, 1.02, f"NODE-TC − GBMTM +{m_:.3f} ({lo_:.3f}–{hi_:.3f})", transform=ax.transAxes, fontsize=5.4,
                ha="center", va="bottom", color="0.35")
        axes[(r, c)] = ax

for (r, c), ax in axes.items():
    ax.set_xlim(-.6, len(ORDER) - .4)
    ax.set_ylim(ext[0] - .02, ext[1] + .02)
    ax.set_yticks([0, .5, 1.0])
    ax.yaxis.grid(True, lw=.4, color="0.9"); ax.set_axisbelow(True)
    ax.spines["left"].set_bounds(0, 1)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    bottom = (r, c) in [(4, 0), (4, 1), (3, 2)]
    if bottom:
        ax.set_xticks(range(len(ORDER)), ORDER, rotation=40, ha="right", rotation_mode="anchor",
                      fontsize=5.6)
        ax.get_xticklabels()[0].set_fontweight("bold")
    else:
        ax.set_xticks(range(len(ORDER)), [])
    if c == 0:
        ax.set_ylabel("ARI", labelpad=2)
    else:
        ax.set_yticklabels([])

# legend in the empty slot of the last row
handles = [Patch(facecolor=COLOR[m], edgecolor=COLOR[m], alpha=.6, label=m) for m in ORDER]
handles += [Patch(facecolor="white", edgecolor="0.15", label="Box: IQR; whiskers: 1.5 × IQR"),
            Line2D([0], [0], color="0.05", lw=1.0, label="Median"),
            Line2D([0], [0], ls="", marker="D", ms=3, mfc="0.6", mec="0.1", mew=.4, label="Mean")]
x_leg = X0 + 2 * (PW + PG)
y_leg = TOP + 4 * PITCH - 6
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x_leg / FW, 1 - y_leg / FH), ncol=1, fontsize=6,
           handlelength=1.6, labelspacing=.45)

finish(fig, "ED_Fig1")
