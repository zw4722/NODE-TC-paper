"""Fig. 3: MIMIC-IV phenotypes (K = 4 fit).

a  K selection: min-max normalised log-likelihood and smallest-cluster share, crossing K*
b  BUN, creatinine, AST and pH by phenotype (6-h patient medians; 10 % winsorised means +/- 1.96 SEM)
c  WBC-lactate conditional vector field (colour: direction; width: speed; grey: 50 % and 90 % density regions)
d  28-day survival after the t0 + 48 h landmark
e  C-index and 28-day AUC of age + sex + clusters for NODE-TC and the baseline methods (5-fold cross-validation)
f, g  ROC curves of the cross-fitted outcome models
Inputs (results/mimic_iv): kscan/k_selection.csv, phenotypes/{labels_meta.json, trajectory_statistics.csv,
field_wbc_lactate.csv, field_speed_scales.json, km_landmark48.csv, km.json},
figure_sources/{baseline_comparison.csv, roc_crossfit_curves.json}.
Output: results/figures/Fig3.pdf, .png. Usage: python figures/figure3.py
"""
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from style import MM, RESULTS, finish

MI = RESULTS / "mimic_iv"
PH = MI / "phenotypes"
FS = MI / "figure_sources"
ORDER = [0, 3, 1, 2]                 # colour codes by falling landmark mortality
DISPLAY = {0: "Multisystem dysfunction", 3: "Cardiorespiratory stress-dominant", 1: "Renal dysfunction-dominant",
           2: "Relatively preserved physiological function"}
ABBR = {0: "MSD", 3: "CRS", 1: "RD", 2: "RPP"}
COLS = {0: "#0072B2", 3: "#CC79A7", 1: "#D55E00", 2: "#009E73"}
METHOD_LABELS = {"NODE-TC": "NODE-TC", "Summary-feature KMeans": "Summary k-means†", "Summary-feature GMM": "Summary GMM",
                 "DTW-KMeans": "DTW k-means", "MFPCA-KMeans": "MFPCA k-means†", "MFPCA-GMM": "MFPCA-GMM"}

mpl.rcParams.update({
    "font.family": "Arial", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "svg.fonttype": "none", "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)


def hdr_threshold(density, mass, dx, dy):
    """Density cut-off of the highest-density region holding `mass` of a grid KDE (density x cell area)."""
    z = np.asarray(density, float).ravel()
    z = np.sort(z[np.isfinite(z) & (z >= 0)])[::-1]
    cumulative = np.cumsum(z * dx * dy)
    return float(z[np.searchsorted(cumulative, mass * cumulative[-1], side="left")])


def reshape_field(g, column, xcol, ycol):
    x, y = np.sort(g[xcol].unique()), np.sort(g[ycol].unique())
    return x, y, g.pivot(index=ycol, columns=xcol, values=column).reindex(index=y, columns=x).to_numpy()


def draw_trajectories(fig, rect):
    """b: 2 x 2 trajectories; one median per patient and 6-h bin, 10 % winsorised means +/- 1.96 SEM."""
    s = pd.read_csv(PH / "trajectory_statistics.csv")
    l, b, w, h = rect
    gx, gy = .07, .035
    cw, ch = (w - gx) / 2, (h - gy) / 2
    specs = [("BUN", "BUN (mg/dL)", [10, 20, 30, 40]), ("Creatinine", "Creatinine (mg/dL)", [.5, 1, 2, 4]),
             ("AST", "AST (U/L)", [30, 100, 300, 1000]), ("pH", "pH", [7.2, 7.3, 7.4])]
    pos = [(l, b + ch + gy, cw, ch), (l + cw + gx, b + ch + gy, cw, ch), (l, b, cw, ch), (l + cw + gx, b, cw, ch)]
    axes = []
    for i, ((var, yl, ticks), p) in enumerate(zip(specs, pos)):
        ax = fig.add_axes(p)
        axes.append(ax)
        lo_all, hi_all = [], []
        for k in ORDER:
            z = s[(s.cluster == k) & (s.var_name == var)].sort_values("hour")
            ax.plot(z.hour, z["mean"], color=COLS[k], lw=1.2)
            ax.fill_between(z.hour, z.lo, z.hi, color=COLS[k], alpha=.15, lw=0)
            lo_all.extend(z.lo.dropna().to_list())
            hi_all.extend(z.hi.dropna().to_list())
        ax.axvline(0, color=".5", ls=(0, (3, 2)), lw=.6)
        ax.set(xlim=(-24, 48), xticks=[-24, 0, 24, 48], yticks=ticks)
        ax.set_ylabel(yl, labelpad=4)
        clean(ax)
        if i < 2:
            ax.tick_params(labelbottom=False)
        if i == 0:
            ax.text(0, 1.01, "$t_0$", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.3,
                    color=".4")
        if var == "Creatinine":
            ax.set_yscale("log", base=2)
            ax.set_yticks([.5, 1, 2, 4])
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.minorticks_off()
        elif var == "AST":
            ax.set_yscale("log")
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.minorticks_off()
            ymin, ymax, pad = min(lo_all), max(hi_all), .08
            ax.set_ylim(ymin * (1 - pad), ymax * (1 + pad))
        else:
            ymin, ymax = min(lo_all), max(hi_all)
            pad = .05 * (ymax - ymin) if ymax > ymin else .05 * max(abs(ymax), 1)
            ax.set_ylim(ymin - pad, ymax + pad)
    fig.text(l + w / 2, b - .045, "Hours relative to $t_0$", ha="center", va="top")
    return axes


def draw_field(fig, rect, xcol, ycol, x_label, y_label):
    """c: 2 x 2 vector fields; colour = direction of (u/SD_x, v/SD_y), width = speed, inside the 90 % region."""
    l, b, w, h = rect
    content = w - .040
    cw = content / (2 + .06)
    gx = .06 * cw
    ch = h / (2 + .30)
    gy = .30 * ch
    pos = [(l, b + ch + gy, cw, ch), (l + cw + gx, b + ch + gy, cw, ch), (l, b, cw, ch), (l + cw + gx, b, cw, ch)]
    field = pd.read_csv(PH / "field_wbc_lactate.csv")
    scales = json.loads((PH / "field_speed_scales.json").read_text())
    sd_x, sd_y = scales[xcol], scales[ycol]
    grids = {}
    supported = []
    for k in ORDER:
        g = field[field.cluster.eq(k)]
        x, y, u = reshape_field(g, "u", xcol, ycol)
        v, den = reshape_field(g, "v", xcol, ycol)[2], reshape_field(g, "density", xcol, ycol)[2]
        dx, dy = float(np.diff(x).mean()), float(np.diff(y).mean())
        grids[k] = x, y, u, v, den, dx, dy
        supported.extend(np.hypot(u / sd_x, v / sd_y)[den >= hdr_threshold(den, .90, dx, dy)].ravel().tolist())
    vmax = float(np.nanquantile(np.asarray(supported, float), .95))      # speed scale for line width
    norm = Normalize(-np.pi, np.pi)
    for i, (k, p) in enumerate(zip(ORDER, pos)):
        ax = fig.add_axes(p)
        x, y, u, v, den, dx, dy = grids[k]
        speed = np.hypot(u / sd_x, v / sd_y)
        t50, t90 = hdr_threshold(den, .50, dx, dy), hdr_threshold(den, .90, dx, dy)
        support = den >= t90
        ax.contourf(x, y, den, levels=[t50, np.inf], colors=["0.93"], zorder=0)
        ax.contour(x, y, den, levels=np.sort([t90, t50]), colors=".6", linewidths=.5, zorder=1)
        outer = ax.streamplot(x, y, u, v, color="0.8", density=.9, linewidth=.5, arrowsize=.7, arrowstyle="-", zorder=2)
        outer.lines.set_alpha(.30)
        outer.arrows.set_visible(False)
        angle = np.arctan2(v / sd_y, u / sd_x)
        inner = ax.streamplot(x, y, np.where(support, u, np.nan), np.where(support, v, np.nan),
                              color=np.where(support, angle, np.nan), cmap="hsv", norm=norm, density=.70,
                              linewidth=.60 * (.5 + 1.3 * np.clip(speed / vmax, 0, 1)), arrowsize=.48, zorder=3)
        for artist in (outer.lines, outer.arrows, inner.lines, inner.arrows):
            artist.set_rasterized(True)
        ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
        ax.set_title(ABBR[k], color=COLS[k], fontweight="normal", pad=2, fontsize=5.5)
        if i < 2:
            ax.tick_params(labelbottom=False)
        if i % 2 == 0:
            ax.set_ylabel(y_label, labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        clean(ax)
    fig.text(l + content / 2, b - .050, x_label, ha="center", va="top")
    cax = fig.add_axes([l + content + .008, b + .20 * h, .012, .60 * h])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="hsv"), cax=cax)
    cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.set_label("Direction", labelpad=2, fontsize=5.5)
    cb.set_ticklabels(["", "", "", "", ""])
    cb.ax.tick_params(labelsize=0, length=1.5)


def draw_km(fig, rect):
    """d: Kaplan-Meier curves after the landmark with 95 % CIs."""
    km = pd.read_csv(PH / "km_landmark48.csv")
    ax = fig.add_axes(rect)
    for k in ORDER:
        g = km[km.cluster.eq(k)]
        ax.step(g.time, g.surv, where="post", color=COLS[k], lw=1.4)
        ax.fill_between(g.time, g.lo, g.hi, step="post", color=COLS[k], alpha=.16, lw=0)
    p = json.loads((PH / "km.json").read_text())["logrank_p"]
    ax.text(.03, .055, "log-rank $P<0.001$" if p < .001 else f"log-rank $P$ = {p:.3f}", transform=ax.transAxes,
            ha="left", va="bottom")
    ax.set(xlim=(0, 26.5), ylim=(.55, 1.005), ylabel="Survival probability", xlabel="Days after landmark ($t_0$ + 48 h)")
    ax.set_xticks([0, 7, 14, 21])
    ax.set_yticks([.6, .7, .8, .9, 1])
    ax.xaxis.labelpad = 2
    clean(ax)


def forest(ax, sub, metric, xlim, title, show_labels):
    y = np.arange(len(sub))
    for i, r in sub.iterrows():
        col = "black" if r.method == "NODE-TC" else ".5"
        mfc = col if r.method == "NODE-TC" else "white"
        val, lo, hi = r[metric], r[metric + "_lcl"], r[metric + "_ucl"]
        ax.errorbar(val, i, xerr=[[val - lo], [hi - val]], fmt="o", color=col, ecolor=col, mfc=mfc, mec=col, ms=4,
                    lw=.8, capsize=1.5, zorder=3)
    ax.axvline(float(sub.loc[sub.method.eq("NODE-TC"), metric].iloc[0]), color="black", ls=(0, (3, 2)), lw=.6, zorder=0)
    ax.set(xlim=xlim, ylim=(len(sub) - .4, -.6))
    ax.set_xlabel(title, labelpad=3)
    ax.set_yticks(y, sub.method if show_labels else [])
    ax.tick_params(axis="y", length=0, labelleft=show_labels)
    clean(ax)
    ax.spines["left"].set_visible(False)
    if show_labels:
        ax.set_yticklabels([])
        for i, r in sub.iterrows():
            ax.text(-.01, i, METHOD_LABELS[r.method], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    clip_on=False)


def draw_methods(fig, rect):
    """e: C-index and 28-day AUC with 95 % bootstrap CIs; † k-means variants."""
    q = pd.read_csv(FS / "baseline_comparison.csv")
    q = q[q.status.eq("INCLUDED") & q.k.eq(4) & q.method.isin(METHOD_LABELS)]
    q = q.assign(order=q.method.map({m: i for i, m in enumerate(
        ["NODE-TC", "Summary-feature KMeans", "Summary-feature GMM", "DTW-KMeans", "MFPCA-KMeans", "MFPCA-GMM"])}))
    q = q.sort_values("order").reset_index(drop=True)
    l, b, w, h = rect
    name_slot, gap = .075, .020
    aw = (w - name_slot - gap) / 2
    a1 = fig.add_axes([l + name_slot, b, aw, h])
    a2 = fig.add_axes([l + name_slot + aw + gap, b, aw, h], sharey=a1)
    forest(a1, q, "cindex", (.65, .722), "C-index", True)
    forest(a2, q, "auc", (.65, .722), "28-day AUC", False)
    a1.set_xticks([.65, .67, .69, .71])
    a2.set_xticks([.65, .67, .69, .71])


ROC = json.loads((FS / "roc_crossfit_curves.json").read_text())
NODE, SOFA_C, LCMM_C, AS_C = "#0B2E4A", "#C2185B", "#7B5EA7", "#8DA0CB"
ROC_SETS = {   # dashed: base model; solid navy: base model + NODE-TC phenotype
    "individual": [("Age + sex", "age_sex", AS_C, .9, "-"),
                   ("Age + sex + baseline SOFA", "age_sex_baseline_sofa", SOFA_C, 1.15, (0, (3, 1.5))),
                   ("Age + sex + baseline SOFA\n+ NODE-TC phenotype", "age_sex_baseline_sofa_nodetc_crossfit", NODE, 1.7, "-")],
    "adjusted": [("Age + sex", "age_sex", AS_C, .9, "-"),
                 ("Age + sex + SOFA-LCMM class", "age_sex_lcmm", LCMM_C, 1.15, (0, (3, 1.5))),
                 ("Age + sex + SOFA-LCMM class\n+ NODE-TC phenotype", "age_sex_lcmm_nodetc_crossfit", NODE, 1.7, "-")],
}


def draw_roc(fig, rect, section):
    """f, g: ROC curves of the cross-fitted models (NODE-TC refitted in each training fold)."""
    ax = fig.add_axes(rect)
    for name, key, color, lw, ls in ROC_SETS[section]:
        c = ROC["curves"][key]
        ax.plot(c["fpr"], c["tpr"], color=color, lw=lw, ls=ls, label=f"{name} ({c['auc']:.3f})",
                zorder=5 if "NODE" in name else 3)
    ax.plot([0, 1], [0, 1], ls=":", color=".7", lw=.6, zorder=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="1 – Specificity", ylabel="Sensitivity")
    ax.text(.04, .97, f"$n$ = {ROC['n']:,}; {ROC['deaths']} deaths", ha="left", va="top", fontsize=5.3, color=".35",
            transform=ax.transAxes)
    ax.set_box_aspect(1)
    lg = ax.legend(loc="lower right", frameon=True, fontsize=5.2, handlelength=1.4, labelspacing=.12, borderaxespad=.15,
                   borderpad=.25, framealpha=.92)
    lg.get_frame().set(edgecolor="none", facecolor="white")
    lg.set_zorder(8)
    clean(ax)


FW, FH = 183, 198
fx = lambda mm: mm / FW             # noqa: E731
OH = 125                            # the b and c panels keep their label offsets of a 125 mm high layout


def rect(x, top, w, h):
    """[left, bottom, width, height] in figure fractions from mm measured from the top-left corner."""
    return [x / FW, 1 - (top + h) / FH, w / FW, h / FH]


def keep_offset(n_before, rect_b, mm):
    """Place the figure texts added since n_before mm below the panel."""
    for t in fig.texts[n_before:]:
        t.set_y(rect_b - mm / FH)


full_n = {int(k): v for k, v in json.loads((PH / "labels_meta.json").read_text())["full_n_by_code"].items()}
fig = plt.figure(figsize=(FW * MM, FH * MM), facecolor="white")
R1, R2, R3 = 18, 81, 140            # row tops (mm)

# a: K selection
ka = fig.add_axes(rect(12, R1, 32, 45))
ks = pd.read_csv(MI / "kscan" / "k_selection.csv").query("k <= 10").sort_values("k")
kv = ks.k.to_numpy(float)
ll, pct = ks.log_likelihood.to_numpy(), ks.min_cluster_pct.to_numpy()
lln = (ll - ll.min()) / (ll.max() - ll.min())
pctn = (pct - pct.min()) / (pct.max() - pct.min())
dd = pctn - lln
cross = [(kv[i] + dd[i] / (dd[i] - dd[i + 1]) * (kv[i + 1] - kv[i]),
          lln[i] + dd[i] / (dd[i] - dd[i + 1]) * (lln[i + 1] - lln[i]))
         for i in range(len(kv) - 1) if dd[i] * dd[i + 1] < 0]
assert len(cross) == 1, cross
kx, ky = cross[0]
ka.plot(kv, lln, "o-", color="#0072B2", ms=2.4, lw=1.0)
ka.plot(kv, pctn, "s-", color="#D55E00", ms=2.2, lw=1.0)
ka.axvline(kx, color=".6", ls=(0, (3, 2)), lw=.6, zorder=0)
ka.plot(kx, ky, "o", color="black", mfc="white", ms=3.8, mew=.8, zorder=5)
ka.text(kx + .4, 1.0, f"$K$* = {kx:.2f}\n$K$ = {int(round(kx))}", fontsize=5.5, va="top")
ka.text(10.2, .55, "Log-likelihood", color="#0072B2", fontsize=5.5, ha="right", va="top")
ka.text(10.2, .30, "Smallest\ncluster (%)", color="#D55E00", fontsize=5.5, ha="right", va="bottom")
ka.set(xlim=(1.5, 10.5), ylim=(-.05, 1.05), xticks=[2, 4, 6, 8, 10], yticks=[0, .5, 1],
       xlabel="Number of clusters, $K$", ylabel="Normalized value")
ka.set_yticklabels(["0", "0.5", "1"])
clean(ka)
print(f"a: K* = {kx:.3f}")

# b: trajectories
r = rect(62, R1, 52, 45)
n0 = len(fig.texts)
axes_b = draw_trajectories(fig, r)
keep_offset(n0, r[1], .045 * OH)
l, b, w, h = r
gx, gy = .07, .035 * OH / FH
cw, ch = (w - gx) / 2, (h - gy) / 2
for ax, pos in zip(axes_b, [(l, b + ch + gy, cw, ch), (l + cw + gx, b + ch + gy, cw, ch), (l, b, cw, ch),
                            (l + cw + gx, b, cw, ch)]):
    ax.set_position(pos)

# c: WBC-lactate field
r = rect(134, R1, 42, 45)
n0 = len(fig.texts)
draw_field(fig, r, "WBC", "Lactate", "WBC ($10^9$/L)", "Lactate (mmol/L)")
keep_offset(n0, r[1], .050 * OH)
[t.set_fontsize(7.3) for t in fig.texts[n0:] if "WBC" in t.get_text()]

# d, e
draw_km(fig, rect(14, R2, 64, 40))
draw_methods(fig, rect(100, R2, 81, 40))

# f, g
draw_roc(fig, rect(14, R3, 48, 48), "individual")
draw_roc(fig, rect(114, R3, 48, 48), "adjusted")

handles = [Line2D([0], [0], color=COLS[k], lw=2) for k in ORDER]
labels = [f"{DISPLAY[k]} ($n$ = {int(full_n[k]):,})" for k in ORDER]
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .995), ncol=2, frameon=False,
           handlelength=1.6, fontsize=6.3, columnspacing=1.1, labelspacing=.35)
for x, top, letter in [(2, R1, "a"), (53, R1, "b"), (125, R1, "c"), (2, R2, "d"), (90, R2, "e"),
                       (2, R3, "f"), (90, R3, "g")]:
    fig.text(fx(x), 1 - (top - 2.5) / FH, letter, fontsize=8, fontweight="bold", ha="left", va="bottom")
finish(fig, "Fig3", facecolor="white")
