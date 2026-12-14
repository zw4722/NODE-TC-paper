"""Extended Data Fig. 6: conditional vector fields of the three colorectal cancer phenotypes in all twelve screened planes.

Model-derived grids and density thresholds written by experiments/colorectal_cancer/vector_fields.py
(results/crc/vector_fields/field_planes12.npz and _meta.json); planes a and b are those of Fig. 4c.
Output: results/figures/ED_Fig6.pdf, .png. Usage: python figures/extended_data_6.py
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from style import RESULTS, finish

mpl.rcParams.update({"font.family": "Arial", "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 5.8,
                     "ytick.labelsize": 5.8, "axes.linewidth": .55, "pdf.fonttype": 42, "xtick.major.size": 2,
                     "ytick.major.size": 2, "xtick.major.width": .55, "ytick.major.width": .55,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
EXP = RESULTS / "crc" / "vector_fields"
Z = np.load(EXP / "field_planes12.npz")
META = json.loads((EXP / "field_planes12_meta.json").read_text(encoding="utf-8"))
LAB = {"CA125": "CA125 (U/mL)", "CA242": "CA242 (U/mL)", "尿素": "Urea (mmol/L)", "白球比": "Albumin/globulin ratio",
       "平均血小板体积": "Mean platelet volume (fL)", "红细胞": "Red blood cell count ($10^{12}$/L)",
       "胆碱酯酶": "Cholinesterase (U/L)", "中性粒细胞绝对值": "Neutrophil count ($10^9$/L)",
       "红细胞平均体积": "Mean corpuscular volume (fL)", "总蛋白": "Total protein (g/L)",
       "乳酸脱氢酶": "Lactate dehydrogenase (U/L)", "前白蛋白": "Prealbumin (mg/L)", "血清白蛋白": "Albumin (g/L)", "CEA": "CEA (ng/mL)"}
assert not any(p["y_log"] for p in META)
ORDER = ["SPR", "GMR", "ERN"]
COLORS = {"SPR": "#009E73", "GMR": "#8E63B5", "ERN": "#A6114F"}
norm = Normalize(-np.pi, np.pi)

MM = 1 / 25.4
FW, FH = 183, 216
PW, GAP, RH, TOP = 22, 2.5, 33, 12      # panel size, column gap, row pitch, top of first row (mm)
fig = plt.figure(figsize=(FW * MM, FH * MM))
for i, p in enumerate(META):
    blk, row = divmod(i, 6)                  # planes a-f left block, g-l right block
    x0 = 15 + blk * 92
    xs, ys = Z[f"p{i}_xs"], Z[f"p{i}_ys"]
    for j, a in enumerate(ORDER):
        ax = fig.add_axes([(x0 + j * (PW + GAP)) / FW, 1 - (TOP + row * RH + PW) / FH, PW / FW, PW / FH])
        u, v, den = (Z[f"p{i}_r{j}_{k}"] for k in ["u", "v", "den"])
        t50, t90 = Z[f"p{i}_r{j}_thr"]
        supp = den >= t90
        ax.contourf(xs, ys, den, levels=[t50, np.inf], colors=["#EEEEEE"], zorder=0)
        ax.contour(xs, ys, den, levels=sorted([t90, t50]), colors="#9CA3A8", linewidths=.45, zorder=1)
        ax.streamplot(xs, ys, u, v, color="#D5D9DC", density=.6, linewidth=.35, arrowstyle="-", zorder=2)
        speed, ang = Z[f"p{i}_r{j}_speed"], Z[f"p{i}_r{j}_angle"]
        width = .5 + .5 * np.clip(speed / p["vmax"], 0, 1)
        ax.streamplot(xs, ys, np.where(supp, u, np.nan), np.where(supp, v, np.nan), color=np.where(supp, ang, np.nan),
                      cmap="hsv", norm=norm, density=.62, linewidth=width, arrowsize=.6, zorder=3)
        ax.set(xlim=(xs.min(), xs.max()), ylim=(ys.min(), ys.max()))
        if p["x_log"]:
            lo, hi = 10 ** xs.min(), 10 ** xs.max()
            ticks = [t for t in [2, 5, 10, 20, 50, 100, 200, 500] if lo <= t <= hi]
            ticks = ticks[::2] if len(ticks) > 4 else ticks
            ax.set_xticks(np.log10(ticks), [str(t) for t in ticks])
        else:
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        if j == 0:
            ax.set_ylabel(LAB[p["y"]], labelpad=1.5)
        else:
            ax.tick_params(labelleft=False)
        if j == 1:
            ax.set_xlabel(LAB[p["x"]], labelpad=1.5)
        if row == 0:
            ax.set_title(a, color=COLORS[a], fontsize=7, fontweight="bold", pad=3)
    fig.text((x0 - 13) / FW, 1 - (TOP + row * RH - 3) / FH, "abcdefghijkl"[i], fontsize=8, fontweight="bold", va="bottom")
cax = fig.add_axes([75 / FW, 1 - 212.5 / FH, 70 / FW, 2.2 / FH])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap="hsv"), cax=cax, orientation="horizontal")
cb.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], labels=["−x", "−y", "+x", "+y", "−x"])
cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
cb.outline.set_linewidth(.4)
fig.text(71 / FW, 1 - 211.4 / FH, "Direction of change", fontsize=6.5, ha="right", va="center")
finish(fig, "ED_Fig6")
