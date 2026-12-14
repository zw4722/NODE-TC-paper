"""Fig. 2: simulation study.

a  latent state of the five prototypes            b  risk load with each cluster's fold threshold
c  ARI of all methods over the 1,620 datasets       d  mean ARI by level of each design factor (95 % t interval over
                                                       the 10 seed blocks)
e  NODE-TC - GBMTM by factor level (10 seed blocks, 95 % t interval)
f  NODE-TC - GBMTM in each of the 162 conditions (10 seeds each; Holm over 162 paired t tests)
Violins in c are drawn in full: Gaussian KDE (bandwidth factor 0.35) evaluated two bandwidths beyond the observed
range, box plot inside.
Inputs: results/simulation/runs_long.csv (collect_results.py), example_trajectories.csv.gz and example_info.json
(example_trajectories.py). Output: results/figures/Fig2.pdf, .png and Fig2f_per_condition_paired_differences.csv.
Usage: python figures/figure2.py
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from style import METHOD_COLOR, METHOD_MARKER, MM, RESULTS, axes_mm, finish, setup

setup()
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})

# ---------------------------------------------------------------- data
d = pd.read_csv(RESULTS / "simulation" / "runs_long.csv")
d = d[d.method.isin(METHOD_COLOR)]
assert d.groupby("method").size().eq(1620).all(), "simulation results incomplete: expected 1,620 datasets per method"
COND = ["visits", "missing", "noise", "k", "obs_dim"]
w = d.pivot_table(index=["seed"] + COND, columns="method", values="ari").reset_index()
assert len(w) == 1620 and w.groupby(COND).size().eq(10).all() and w.groupby(COND).ngroups == 162, \
    "expected 162 conditions x 10 seeds"

# methods in the order of Table 1, labels as in the text
ORDER = ["NODE-TC", "GBMTM", "Grid-HMM", "PACE k-means", "DTW k-means", "PACE-GMM", "HMM mixture"]
COLOR, MARK = METHOD_COLOR, METHOD_MARKER


def seed_block(g):
    x = (g["NODE-TC"] - g["GBMTM"]).groupby(g.seed).mean().to_numpy()
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(.975, len(x) - 1) * se
    return m, m - h, m + h


def violin_full(ax, y, pos, color, width=.82, box_w=.18, cut=2.0):
    """Full violin: KDE drawn `cut` bandwidths past the data range (tapered ends), box plot inside
    (box = IQR, whiskers = 1.5 × IQR, line = median), diamond = mean."""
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


# per-condition paired differences and Holm-adjusted paired t tests
rows = []
for key, g in w.groupby(COND):
    x = (g["NODE-TC"] - g["GBMTM"]).to_numpy()
    h = stats.t.ppf(.975, 9) * x.std(ddof=1) / np.sqrt(10)
    rows.append(dict(zip(COND, key), diff=x.mean(), lo=x.mean() - h, hi=x.mean() + h, p=stats.ttest_1samp(x, 0).pvalue))
pc = pd.DataFrame(rows).sort_values("diff").reset_index(drop=True)
order = np.argsort(pc.p.to_numpy())
adj = np.empty(len(pc))
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, min(1.0, (len(pc) - rank) * pc.p[idx]))
    adj[idx] = running
pc["p_holm"] = adj
pc["sig"] = pc.p_holm < .05

# numbers quoted in the text
means = d.groupby("method").ari.mean()
print("mean ARI:", {m: round(means[m], 3) for m in ORDER})
print("overall NODE-TC - GBMTM:", np.round(seed_block(w), 3))
print("conditions with positive mean difference:", int((pc["diff"] > 0).sum()), "/ 162;",
      "Holm P < 0.05:", int(pc.sig.sum()))

# ---------------------------------------------------------------- figure
FW, FH = 183, 174
fig = plt.figure(figsize=(FW * MM, FH * MM))


def head(ax, letter, title, dx=-10):
    pos = ax.get_position()
    fig.text(pos.x0 + dx * MM / (FW * MM), pos.y1 + 4.2 * MM / (FH * MM), letter, fontsize=8, fontweight="bold",
             ha="left", va="bottom")
    fig.text(pos.x0 + (dx + 4) * MM / (FW * MM), pos.y1 + 4.2 * MM / (FH * MM), title, fontsize=7, ha="left", va="bottom")


# ---- a, b: prototype trajectories
ex = pd.read_csv(RESULTS / "simulation" / "example_trajectories.csv.gz")
info = json.loads((RESULTS / "simulation" / "example_info.json").read_text())
PNAME = ["Stable", "Early transition", "Late transition", "Intermediate transition", "High resilience"]
PCOL = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]
GRID = np.linspace(0, 10, 101)
for i, (col, letter, title, ylab) in enumerate([("z", "a", "Latent state", r"$\zeta$"),
                                                 ("r", "b", "Risk load and fold threshold", r"$\rho$")]):
    ax = axes_mm(fig, 14 + i * 60, 16, 46, 34)
    for k in range(5):
        g = ex[ex.k == k]
        ids = g.id.unique()
        for pid in ids[:10]:
            s = g[g.id == pid]
            ax.plot(s.t, s[col], color=PCOL[k], lw=.35, alpha=.45)
        med = np.median([np.interp(GRID, s.t, s[col]) for _, s in g[g.id.isin(ids[:150])].groupby("id")], axis=0)
        ax.plot(GRID, med, color=PCOL[k], lw=1.3)
        if col == "r":
            ax.axhline(info["r_c"][k], color=PCOL[k], lw=.6, ls=(0, (3, 2)))
    if col == "r":
        ax.text(9.9, 0.335, r"$\rho_c$ ($\mu \approx 1$)", fontsize=6, ha="right", va="top", color="0.25")
        ax.text(.15, 1.07, r"$\rho_c$ ($\mu \approx 2$)", fontsize=6, ha="left", va="bottom", color="0.25")
    else:
        ax.set_yticks([-1, 0, 1])
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Time", labelpad=1)
    ax.set_ylabel(ylab, labelpad=2)
    head(ax, letter, title)
fig.legend(handles=[Line2D([0], [0], color=PCOL[k], lw=1.3, label=PNAME[k]) for k in (0, 1, 3, 2, 4)],
           loc="upper left", bbox_to_anchor=(12 * MM / (FW * MM), 1 - 1.5 * MM / (FH * MM)), ncol=5, fontsize=6,
           columnspacing=1.2, handlelength=1.6)

# ---- c: overall ARI (full violins)
ax = axes_mm(fig, 136, 16, 44, 34)
lo_all, hi_all = [], []
for i, m in enumerate(ORDER):
    lo, hi = violin_full(ax, d[d.method == m].ari, i, COLOR[m])
    lo_all.append(lo); hi_all.append(hi)
ax.set_xlim(-.6, len(ORDER) - .4)
ax.set_ylim(min(lo_all) - .02, max(hi_all) + .02)
ax.set_yticks([0, .2, .4, .6, .8, 1.0])
ax.yaxis.grid(True, lw=.4, color="0.9"); ax.set_axisbelow(True)
ax.spines["left"].set_bounds(0, 1)
ax.set_xticks(range(len(ORDER)), ORDER, rotation=40, ha="right", rotation_mode="anchor", fontsize=5.6)
ax.tick_params(axis="x", length=0)
ax.get_xticklabels()[0].set_fontweight("bold")
ax.set_ylabel("ARI", labelpad=2)
head(ax, "c", "All 1,620 datasets")

# ---- d: mean ARI by factor level
FACT = [("visits", "Planned visits", ["2-3", "3-5", "4-8"], ["2–3", "3–5", "4–8"]),
        ("obs_dim", r"Observation dimension $D$", [5, 10, 20], ["5", "10", "20"]),
        ("noise", r"Noise $\sigma_\varepsilon$", [.1, .3, .5], ["0.1", "0.3", "0.5"]),
        ("k", r"Number of clusters $K$", [3, 4, 5], ["3", "4", "5"]),
        ("missing", r"Visit missingness $p_{\mathrm{miss}}$", [.1, .3], ["0.1", "0.3"])]
for j, (f, title, levels, ticks) in enumerate(FACT):
    ax = axes_mm(fig, 14 + j * 34.5, 78, 27, 30)
    xs = np.arange(len(levels))
    for m in ORDER[::-1]:
        sb = [d[(d.method == m) & (d[f] == lv)].groupby("seed").ari.mean() for lv in levels]
        y = np.array([s.mean() for s in sb])
        h = np.array([stats.t.ppf(.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s)) for s in sb])
        nt = m == "NODE-TC"
        dx = (ORDER.index(m) - (len(ORDER) - 1) / 2) * .075
        ax.errorbar(xs + dx, y, yerr=h, color=COLOR[m], lw=1.2 if nt else .6, elinewidth=.5, capsize=0,
                    marker=MARK[m], ms=3.0 if nt else 2.4, mec="white", mew=.3, zorder=4 if nt else 3)
    ax.set_xticks(xs, ticks)
    ax.set_xlim(-.5, len(levels) - .5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.grid(True, lw=.4, color="0.9"); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=6.4, pad=2)
    if j == 0:
        ax.set_ylabel("Mean ARI", labelpad=2)
        head(ax, "d", "Mean ARI by design factor")
    else:
        ax.set_yticklabels([])
fig.legend(handles=[Line2D([0], [0], color=COLOR[m], lw=1.4 if m == "NODE-TC" else .8, marker=MARK[m], ms=3,
                           mec="white", mew=.4, label=m) for m in ORDER],
           loc="upper left", bbox_to_anchor=(12 * MM / (FW * MM), 1 - 62 * MM / (FH * MM)), ncol=7, fontsize=6,
           columnspacing=1.1, handlelength=1.8)

# ---- e: NODE-TC − GBMTM by factor level
ITEMS = [("All datasets", lambda x: x.seed > 0)]
GROUP_GAP = []
for f, title, levels, ticks in FACT:
    GROUP_GAP.append(len(ITEMS))
    short = {"visits": "Visits", "missing": r"$p_{\mathrm{miss}}$", "k": r"$K$", "noise": r"$\sigma_\varepsilon$",
             "obs_dim": r"$D$"}[f]
    for lv, tk in zip(levels, ticks):
        ITEMS.append((f"{short} = {tk}" if f != "visits" else f"Visits {tk}", lambda x, f=f, lv=lv: x[f] == lv))
ypos, y = [], 0.0
for n in range(len(ITEMS)):
    if n in GROUP_GAP:
        y += .6
    ypos.append(y); y += 1
ax = axes_mm(fig, 22, 122, 20, 40)
for (lab, sel), yy in zip(ITEMS, ypos):
    m, lo, hi = seed_block(w[sel(w)])
    ax.plot([lo, hi], [yy, yy], color="0.2", lw=.8, solid_capstyle="butt")
    ax.plot(m, yy, "s", ms=3.2, color=COLOR["NODE-TC"], mec="white", mew=.4, zorder=3)
    ax.text(.2, yy, f"{m:.3f} ({lo:.3f}–{hi:.3f})", fontsize=5.4, va="center", ha="left", color="0.25")
ax.axvline(0, color="0.5", lw=.6, ls=(0, (3, 2)))
ax.set_yticks(ypos, [it[0] for it in ITEMS], fontsize=6)
ax.set_ylim(ypos[-1] + .7, -.7)
ax.set_xlim(-.02, .2)
ax.set_xticks([0, .1])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("NODE-TC − GBMTM (ARI)", labelpad=1.5)
ax.spines["left"].set_visible(False)
for t in ax.texts:
    t.set_clip_on(False)
head(ax, "e", "Paired difference by factor level", dx=-18)

# ---- f: NODE-TC − GBMTM in each condition
ax = axes_mm(fig, 74, 122, 106, 40)
xs = np.arange(1, len(pc) + 1)
ax.vlines(xs, pc.lo, pc.hi, color="0.75", lw=.45, zorder=1)
ax.scatter(xs[~pc.sig], pc["diff"][~pc.sig], s=6, facecolor="white", edgecolor=COLOR["NODE-TC"], lw=.5, zorder=3)
ax.scatter(xs[pc.sig], pc["diff"][pc.sig], s=6, facecolor=COLOR["NODE-TC"], edgecolor=COLOR["NODE-TC"], lw=.5, zorder=3)
ax.axhline(0, color="0.5", lw=.6, ls=(0, (3, 2)))
ax.set_xlim(0, len(pc) + 1)
ax.set_xticks([1, 40, 80, 120, 162])
ax.set_xlabel("Condition (ranked by mean difference)", labelpad=1.5)
ax.set_ylabel("NODE-TC − GBMTM (ARI)", labelpad=2)
ax.yaxis.grid(True, lw=.4, color="0.9"); ax.set_axisbelow(True)
n_pos, n_sig = int((pc["diff"] > 0).sum()), int(pc.sig.sum())
ax.text(.03, .96, f"Higher for NODE-TC in {n_pos} of 162 conditions\nHolm-adjusted $P$ < 0.05 in {n_sig}",
        transform=ax.transAxes, fontsize=5.8, va="top", ha="left", color="0.2", bbox=dict(fc="white", ec="none", pad=.6))
ax.legend(handles=[Line2D([0], [0], ls="", marker="o", ms=3, mfc=COLOR["NODE-TC"], mec=COLOR["NODE-TC"],
                          label="Holm-adjusted $P$ < 0.05"),
                   Line2D([0], [0], ls="", marker="o", ms=3, mfc="white", mec=COLOR["NODE-TC"], label="Not significant"),
                   Line2D([0], [0], color="0.75", lw=.8, label="95% CI (10 seeds)")],
          loc="upper left", bbox_to_anchor=(.02, .80), fontsize=5.6, handletextpad=.4, borderaxespad=.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
head(ax, "f", "Paired difference in each of the 162 conditions")

finish(fig, "Fig2")
pc.to_csv(RESULTS / "figures" / "Fig2f_per_condition_paired_differences.csv", index=False)
