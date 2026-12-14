"""Fig. 4: colorectal cancer phenotypes (K = 3 fit).

a  K selection: min-max normalised log-likelihood and smallest-cluster share, crossing K*
b  trajectories of four variables by phenotype (10 % winsorised mean +/- 1.96 SEM; open circles: < 30 patients)
c  conditional vector fields of the first two selected planes (colour: direction; width: speed; grey: 50 % and 90 %
   density regions)
d  overall survival after the 36-month landmark        e  hazard ratios adjusted for age, sex and AJCC stage
f  24-month AUC after the landmark, clinical covariates plus each method's clusters
Inputs (results/crc): kscan/k_selection.csv, phenotypes/trajectories_four_markers.json,
vector_fields/field_planes12.npz and _meta.json, survival/*, baselines/comparison_landmark36.csv.
Output: results/figures/Fig4.pdf, .png. Usage: python figures/figure4.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

from style import MM, RESULTS, finish

CRC = RESULTS / "crc"
BLUE, ORANGE = "#0072B2", "#D55E00"
INK, MUTED = "#222222", "#626970"
COL = {"SPR": "#009E73", "GMR": "#8E63B5", "ERN": "#A6114F"}
NAME = {"SPR": "Stable postoperative recovery", "GMR": "Gradual marker rise",
        "ERN": "Early rebound with nutritional decline"}
FLAB = {"CA125": "CA125 (U/mL)", "血清白蛋白": "Albumin (g/L)", "白球比": "Albumin/globulin ratio"}
FW, FH = 180, 190


def setup():
    arial = Path("C:/Windows/Fonts/arial.ttf")
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "axes.labelsize": 7,
        "axes.titlesize": 7.2, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2, "axes.linewidth": .65,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 3,
        "axes.spines.right": False, "axes.spines.top": False,
        "legend.frameon": False, "lines.linewidth": 1.1,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def axmm(fig, x, y, w, h):
    """Axes at x, y (mm from the top left, layout coordinates shifted up by 8 mm) of size w x h mm."""
    fw, fh = fig.get_size_inches() / MM
    y = y - 8
    return fig.add_axes([x / fw, 1 - (y + h) / fh, w / fw, h / fh])


def txt(fig, x, y, s, size=7, weight="normal", color=INK, ha="left", va="top", **kw):
    fw, fh = fig.get_size_inches() / MM
    y = y - 8
    return fig.text(x / fw, 1 - y / fh, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, **kw)


def panel(fig, x, y, letter, title):
    txt(fig, x, y, letter, size=9, weight="bold")
    txt(fig, x + 4.2, y + .25, title, size=7.7)


setup()
lm = json.loads((CRC / "survival" / "crc_landmark_survival.json").read_text())["landmark36"]
size = lm["cluster_sizes_full"]
fig = plt.figure(figsize=(FW * MM, FH * MM))
fig.legend(handles=[Line2D([0], [0], color=COL[a], lw=1.6, label=f"{NAME[a]} ({a}; $n$ = {size[a]:,})")
                    for a in ["SPR", "GMR", "ERN"]],
           loc="upper left", bbox_to_anchor=(1.5 / 180, 1 - 1.5 / FH), ncol=3, frameon=False, fontsize=6.4,
           handlelength=1.8, handletextpad=.5, columnspacing=1.5, borderaxespad=0)

# ---- a: K selection
panel(fig, 2, 18, "a", "Cluster number")
ks = pd.read_csv(CRC / "kscan" / "k_selection.csv").sort_values("num_clusters")
kv, ll, pct = ks.num_clusters.to_numpy(), ks.log_likelihood.to_numpy(), ks.min_cluster_fraction.to_numpy() * 100
lln = (ll - ll.min()) / (ll.max() - ll.min())
pctn = (pct - pct.min()) / (pct.max() - pct.min())
dd = pctn - lln
cross = [(kv[i] + dd[i] / (dd[i] - dd[i + 1]) * (kv[i + 1] - kv[i]), lln[i] + dd[i] / (dd[i] - dd[i + 1]) * (lln[i + 1] - lln[i]))
         for i in range(len(kv) - 1) if dd[i] * dd[i + 1] < 0]
assert len(cross) == 1, cross
kx, ky = cross[0]
ax = axmm(fig, 14, 28, 28, 34)
ax.plot(kv, lln, "o-", color=BLUE, ms=2.8, lw=1.1, label="Log-likelihood")
ax.plot(kv, pctn, "s-", color=ORANGE, ms=2.6, lw=1.1, label="Smallest cluster (%)")
ax.axvline(kx, color="#9AA0A6", lw=.6, ls="--", zorder=0)
ax.plot(kx, ky, "o", color=INK, mfc="white", ms=4, mew=.9, zorder=5)
ax.text(3.3, .37, f"$K$* = {kx:.2f}\n$K$ = {int(round(kx))}", fontsize=6.2, va="center")
ax.set(xlim=(1.8, 6.2), ylim=(-.04, 1.04), xticks=range(2, 7), yticks=[0, .5, 1],
       xlabel="Number of clusters, $K$", ylabel="Normalized value")
ax.legend(loc="lower left", bbox_to_anchor=(-.08, 1.0), fontsize=5.6, handlelength=1.6, borderaxespad=.2,
          labelspacing=.25)

# ---- b: trajectories
panel(fig, 49, 18, "b", "Postoperative trajectories")
tr = {m["marker"]: m for m in json.loads((CRC / "phenotypes" / "trajectories_four_markers.json").read_text(encoding="utf-8"))}
specs = [("CEA", "CEA (ng/mL)", True), ("血清白蛋白", "Albumin (g/L)", False),
         ("前白蛋白", "Prealbumin (mg/L)", False), ("红细胞", "Red blood cell count ($10^{12}$/L)", False)]
for j, (key, label, lg) in enumerate(specs):
    ax = axmm(fig, 58 + j * 30.2, 28, 23.7, 34)
    for a in ["SPR", "GMR", "ERN"]:
        pts = next(s for s in tr[key]["series"] if s["abbr"] == a)["points"]
        x = np.array([p["year"] * 12 for p in pts])
        m = np.array([p["mean"] for p in pts])
        lo, hi = np.array([p["lo"] for p in pts]), np.array([p["hi"] for p in pts])
        ax.fill_between(x, lo, hi, color=COL[a], alpha=.16, lw=0)
        ax.plot(x, m, color=COL[a], lw=1.1)
        sparse = [i for i, p in enumerate(pts) if p["n"] < 30]
        ax.plot(x[0], m[0], "o", color=COL[a], ms=2.5)
        if sparse:
            ax.plot(x[sparse], m[sparse], "o", mfc="white", mec=COL[a], mew=.65, ms=2.8)
    ax.set_title(label, pad=4, fontsize=6.2)
    ax.set(xlim=(-2, 36), xticks=[0, 12, 24, 36], xticklabels=["0", "12", "24", "36"])
    if lg:
        ax.set_yscale("log")
        ax.set_ylim(1, 1100)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.minorticks_off()
    else:
        ax.yaxis.set_major_locator(MaxNLocator(4))
txt(fig, 114, 68, "Months after surgery (preoperative measurements pooled at month 0)", ha="center", size=6.1)

# ---- c: conditional vector fields, first two selected planes
panel(fig, 2, 77, "c", "Conditional dynamics")
z = np.load(CRC / "vector_fields" / "field_planes12.npz")
meta = json.loads((CRC / "vector_fields" / "field_planes12_meta.json").read_text(encoding="utf8"))
norm = Normalize(-np.pi, np.pi)
for i, p in enumerate(meta[:2]):
    xs, ys = z[f"p{i}_xs"], z[f"p{i}_ys"]
    for j, a in enumerate(["SPR", "GMR", "ERN"]):
        ax = axmm(fig, 12 + j * 26, 87 + i * 31, 22, 22)
        u, v, den = (z[f"p{i}_r{j}_{k}"] for k in ["u", "v", "den"])
        t50, t90 = z[f"p{i}_r{j}_thr"]
        supp = den >= t90
        ax.contourf(xs, ys, den, levels=[t50, np.inf], colors=["#EEEEEE"], zorder=0)
        ax.contour(xs, ys, den, levels=sorted([t90, t50]), colors="#9CA3A8", linewidths=.45, zorder=1)
        ax.streamplot(xs, ys, u, v, color="#D5D9DC", density=.65, linewidth=.35, arrowstyle="-", zorder=2)
        speed, ang = z[f"p{i}_r{j}_speed"], z[f"p{i}_r{j}_angle"]
        width = .5 + .5 * np.clip(speed / p["vmax"], 0, 1)
        ax.streamplot(xs, ys, np.where(supp, u, np.nan), np.where(supp, v, np.nan), color=np.where(supp, ang, np.nan),
                      cmap="hsv", norm=norm, density=.72, linewidth=width, arrowsize=.65, zorder=3)
        ax.set(xlim=(xs.min(), xs.max()), ylim=(ys.min(), ys.max()))
        if p["x_log"]:
            ticks = [t for t in [5, 10, 20, 50] if xs.min() <= np.log10(t) <= xs.max()]
            ax.set_xticks(np.log10(ticks), [str(t) for t in ticks])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if j == 0:
            ax.set_ylabel(FLAB[p["y"]])
        else:
            ax.tick_params(labelleft=False)
        if i == 0:
            ax.set_title(a, color=COL[a], fontweight="bold", pad=4)
        if j == 1:
            ax.set_xlabel(FLAB[p["x"]], labelpad=2)
cax = axmm(fig, 89, 96, 2, 32)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="hsv"), cax=cax)
cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=["−x", "−y", "+x", "+y", "−x"])
cb.ax.tick_params(labelsize=5.5, length=1, pad=1)
cb.outline.set_linewidth(.4)
cb.set_label("Direction", size=6, labelpad=2)

# ---- d: survival after the 36-month landmark
panel(fig, 104, 77, "d", "Survival after 36-month landmark")
km = pd.read_csv(CRC / "survival" / "km_os_landmark36.csv")
risk = pd.read_csv(CRC / "survival" / "km_at_risk_landmark36.csv")
ax = axmm(fig, 116, 87, 60, 38)
for a in ["SPR", "GMR", "ERN"]:
    sub = km[km.phenotype == a]
    ax.fill_between(sub.time, sub.lo, sub.hi, color=COL[a], alpha=.14, step="post", lw=0)
    ax.step(sub.time, sub.surv, where="post", color=COL[a], lw=1.1)
ax.set(xlim=(0, 100), ylim=(0, 1.02), xticks=[0, 24, 48, 72, 96], ylabel="Survival probability",
       xlabel="Months after landmark")
ax.text(.04, .08, "log-rank $P$ < 0.001", transform=ax.transAxes, fontsize=6.2)
txt(fig, 116, 82, f"$n$ = {lm['n']:,}; {lm['deaths']} deaths", size=6, color=MUTED)
txt(fig, 114, 134, "No. at risk", size=5.9, color=MUTED)
for i, a in enumerate(["SPR", "GMR", "ERN"]):
    yy = 138 + i * 3.3
    txt(fig, 113, yy, a, ha="right", size=5.7, color=COL[a], weight="bold")
    for t in [0, 24, 48, 72, 96]:
        n = risk[(risk.phenotype == a) & (risk.time == t)].at_risk.iloc[0]
        txt(fig, 116 + 60 * t / 100, yy, f"{n:,}", ha="center", size=5.7)

# ---- e: adjusted hazard ratios
panel(fig, 2, 151, "e", "Adjusted hazard ratios at the landmark")
panel(fig, 104, 151, "f", "36-month landmark discrimination")
adj = lm["hr_adjusted_age_sex_ajcc"]
ax = axmm(fig, 14, 165, 44, 24)
trans = blended_transform_factory(ax.transAxes, ax.transData)
for i, (a, hr, lo, hi) in enumerate([("SPR", 1, None, None), ("GMR", *adj["GMR"][:3]), ("ERN", *adj["ERN"][:3])]):
    if lo is not None:
        ax.plot([lo, hi], [i, i], color=COL[a], lw=1.15)
    ax.plot(hr, i, "s", color=COL[a], ms=3.8)
    ax.text(1.16, i, "Reference" if lo is None else f"{hr:.2f} ({lo:.2f}–{hi:.2f})", transform=trans, va="center",
            fontsize=6.2)
ax.axvline(1, color="#7F868B", ls="--", lw=.65)
ax.set_xscale("log")
ax.set(xlim=(.8, 11), ylim=(2.55, -.55), yticks=range(3), yticklabels=["SPR", "GMR", "ERN"], xticks=[1, 2, 4, 8],
       xlabel="Hazard ratio (95% CI)")
ax.set_xticklabels(["1", "2", "4", "8"])
ax.minorticks_off()
txt(fig, 14, 156, f"Age, sex and AJCC stage adjusted; $n$ = {lm['n']:,}", size=5.9, color=MUTED)

# ---- f: 24-month AUC after the landmark
methods = [("NODE-TC", "NODE-TC"), ("Summary-GMM", "Summary GMM"), ("Summary-KMeans", "Summary k-means"),
           ("MFPCA-GMM", "MFPCA-GMM (PACE)"), ("GBMTM", "GBMTM"), ("DTW-KMeans", "DTW k-means")]
ax = axmm(fig, 134, 165, 34, 24)
records = {r["method"]: r for r in pd.read_csv(CRC / "baselines" / "comparison_landmark36.csv").to_dict("records")}
for i, (method, label) in enumerate(methods):
    r = records[method]
    col = "#111111" if method == "NODE-TC" else "#777777"
    ax.plot([r["auc24_lo"], r["auc24_hi"]], [i, i], color=col, lw=1.0, ls="-")
    ax.plot(r["auc24"], i, "o", ms=2.6, color=col, mfc=col, mew=.65)
    ax.text(1.10, i, f"{r['auc24']:.3f}", transform=blended_transform_factory(ax.transAxes, ax.transData),
            va="center", fontsize=5.7)
ax.set(xlim=(.60, .79), ylim=(5.6, -.6), xticks=[.60, .65, .70, .75], yticks=range(6),
       yticklabels=[p[1] for p in methods], xlabel="24-month AUC (95% CI)")
ax.tick_params(axis="y", labelsize=5.7, pad=2, length=0)
ax.get_yticklabels()[0].set_color("#111111")
ax.get_yticklabels()[0].set_fontweight("bold")
txt(fig, 116, 156, f"$n$ = {lm['n']:,}; {lm['deaths']} deaths", size=5.9, color=MUTED)
txt(fig, 116, 160, "Clinical covariates + phenotype; apparent performance", size=5.6, color=MUTED)
finish(fig, "Fig4")
