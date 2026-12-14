"""Extended Data Fig. 4: conditional vector fields of the four MIMIC-IV phenotypes in eight planes.

Planes are chosen from the scores of all 276 planes (experiments/mimic_iv/vector_fields.py select) by a greedy
maximin rule: among planes in which every pair of clusters shares at least 150 grid cells, add the plane that
maximises the smallest of the six cluster-pair direction divergences averaged over the planes chosen so far (plus
0.35 x their mean and a small support term), each variable used once.
Inputs: results/mimic_iv/vector_fields/plane_selection_full24.csv and all276_field_grids.parquet (model-derived grids).
Output: results/figures/ED_Fig4.pdf, .png. Usage: python figures/extended_data_4.py
"""
import math
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from style import RESULTS, finish

ORDER = (0, 3, 1, 2)
PAIRS = list(combinations(ORDER, 2))
MIN_COMMON_CELLS = 150
N_SELECT = 8
NAME = {"AnionGap": "Anion gap", "RespRate": "Respiratory rate", "HeartRate": "Heart rate", "SpO2": "SpO$_2$"}
UNIT = {
    "Potassium": "mmol/L", "Sodium": "mmol/L", "Creatinine": "mg/dL",
    "Chloride": "mmol/L", "BUN": "mg/dL", "Bicarbonate": "mmol/L",
    "Hemoglobin": "g/dL", "AnionGap": "mmol/L", "Platelet": "$10^9$/L",
    "WBC": "$10^9$/L", "HeartRate": "beats/min", "SpO2": "%",
    "RespRate": "/min", "INR": "ratio", "SBP": "mmHg",
    "DBP": "mmHg", "PTT": "s", "Lactate": "mmol/L",
    "Lymphocytes": "%", "AST": "U/L", "ALT": "U/L",
    "Bilirubin_Total": "mg/dL", "pH": "", "Albumin": "g/dL",
}
COLORS = {0: "#0072B2", 3: "#CC79A7", 1: "#D55E00", 2: "#009E73"}
ROW = {0: "MSD", 3: "CRS", 1: "RD", 2: "RPP"}

plt.rcParams.update({
    "font.family": "Arial", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42,
    "axes.linewidth": 0.55, "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": .55, "ytick.major.width": .55,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
})


def select_planes(scores: pd.DataFrame) -> pd.DataFrame:
    """Support-constrained greedy maximin over the six cluster-pair divergences, disjoint variables."""
    s = scores.copy()
    arr = np.stack(s.pairwise_1_minus_cosine.str.split(";").map(lambda values: np.array([float(v) for v in values])))
    assert arr.shape == (276, 6), "expected 276 variable planes x 6 cluster pairs"
    candidates = s.index[s.min_pair_grid_cells >= MIN_COMMON_CELLS].tolist()
    selected: list[int] = []
    used: set[str] = set()
    for _ in range(N_SELECT):
        choices = []
        for i in candidates:
            r = s.loc[i]
            if r.x_variable in used or r.y_variable in used:
                continue
            ids = selected + [i]
            six_mean = arr[ids].mean(axis=0)
            objective = (six_mean.min() + 0.35 * six_mean.mean()
                         + 0.025 * math.log1p(s.loc[ids, "min_pair_grid_cells"].min()))
            choices.append((objective, i))
        _, i = max(choices, key=lambda x: x[0])
        selected.append(i)
        used.update([s.loc[i, "x_variable"], s.loc[i, "y_variable"]])
    return s.loc[selected, ["x_variable", "y_variable"]]


def hdr_threshold(density: np.ndarray, mass: float) -> float:
    """Threshold enclosing `mass` of grid-approximated KDE probability."""
    z = np.sort(density.ravel())[::-1]
    cs = np.cumsum(z)
    return float(z[min(int(np.searchsorted(cs, mass * cs[-1])), len(z) - 1)])


def grid(g: pd.DataFrame, column: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return g.pivot(index="y_value", columns="x_value", values=column).reindex(index=y, columns=x).to_numpy()


def label(name):
    return f"{NAME.get(name, name)} ({UNIT[name]})" if UNIT[name] else NAME.get(name, name)


def draw_field(ax, g: pd.DataFrame, label_x: bool) -> None:
    x = np.sort(g.x_value.unique())
    y = np.sort(g.y_value.unique())
    u, v, den = grid(g, "u", x, y), grid(g, "v", x, y), grid(g, "density", x, y)
    support = grid(g, "hdr90", x, y).astype(bool)
    t50, t90 = hdr_threshold(den, .5), hdr_threshold(den, .9)
    # grey: 50 % density region; contours: 50 % and 90 %
    if np.isfinite(t50) and t50 < float(den.max()):
        ax.contourf(x, y, den, levels=[t50, float(den.max()) * 1.001], colors=["0.93"], zorder=0)
    levels = [level for level in sorted(set([t90, t50])) if float(den.min()) < level < float(den.max())]
    if levels:
        ax.contour(x, y, den, levels=levels, colors="0.68", linewidths=.5, zorder=1)
    # outside the 90 % region: faint, without arrowheads
    outer = ax.streamplot(x, y, u, v, density=.76, color="0.82", linewidth=.43, arrowstyle="-", zorder=1)
    outer.lines.set_alpha(.24)
    outer.lines.set_rasterized(True)
    outer.arrows.set_rasterized(True)
    # colour: direction after scaling each axis by its plotted range
    angle = np.arctan2(v / max(np.ptp(y), 1e-12), u / max(np.ptp(x), 1e-12))
    mu, mv = np.where(support, u, np.nan), np.where(support, v, np.nan)
    if np.isfinite(mu).sum() >= 4 and np.nanmax(np.hypot(mu, mv)) > 1e-10:
        inner = ax.streamplot(x, y, mu, mv, color=np.where(support, angle, np.nan), cmap="hsv",
                              norm=Normalize(-np.pi, np.pi), density=.76, linewidth=.78, arrowsize=.65, zorder=3)
        inner.lines.set_rasterized(True)
        inner.arrows.set_rasterized(True)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.tick_params(axis="both", length=2, pad=1, labelsize=5.8)
    if label_x:
        ax.set_xlabel(label(g.x_variable.iloc[0]), labelpad=1)
    else:
        ax.tick_params(labelbottom=False)
    ax.set_ylabel(label(g.y_variable.iloc[0]), labelpad=1)


V = RESULTS / "mimic_iv" / "vector_fields"
selected = select_planes(pd.read_csv(V / "plane_selection_full24.csv"))
sel = list(zip(selected.x_variable, selected.y_variable))
print("selected planes:", sel)
field = pd.read_parquet(V / "all276_field_grids.parquet")
MM = 1 / 25.4
FW, FH = 183, 241
PH, PITCH, BTOP = 21, 25, (12, 126)      # panel height, row pitch, top of each block (mm)
fig = plt.figure(figsize=(FW * MM, FH * MM))
for k, (xn, yn) in enumerate(sel):
    b, c = divmod(k, 4)
    pair = field[field.x_variable.eq(xn) & field.y_variable.eq(yn)]
    for r, cl in enumerate(ORDER):
        ax = fig.add_axes([(22 + c * 41) / FW, 1 - (BTOP[b] + r * PITCH + PH) / FH, 31 / FW, PH / FH])
        draw_field(ax, pair[pair.cluster.eq(cl)], label_x=r == 3)
        ax.tick_params(labelsize=5.8)
        ax.xaxis.label.set_size(6.5)
        ax.yaxis.label.set_size(6.5)
        if c == 0:
            fig.text(2 / FW, 1 - (BTOP[b] + r * PITCH + PH / 2) / FH, ROW[cl], color=COLORS[cl], fontsize=7.5,
                     fontweight="bold", va="center")
    fig.text((12 + c * 41) / FW, 1 - (BTOP[b] - 3.5) / FH, "abcdefgh"[k], fontsize=8, fontweight="bold", va="bottom")
cax = fig.add_axes([70 / FW, 1 - 236 / FH, 70 / FW, 2.2 / FH])
cb = fig.colorbar(ScalarMappable(norm=Normalize(-np.pi, np.pi), cmap="hsv"), cax=cax, orientation="horizontal")
cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=["−x", "−y", "+x", "+y", "−x"])
cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
fig.text(66 / FW, 1 - 235 / FH, "Direction of change", fontsize=6.5, ha="right", va="center")
finish(fig, "ED_Fig4")
