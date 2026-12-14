"""Settings and helpers shared by the figure scripts.

Figures are drawn at their layout size, saved as PDF, then rescaled as vector graphics to a width of 180 mm; the PNG
is rendered from the rescaled PDF at 600 dpi. Inputs are read from results/ (aggregate outputs of the analysis
scripts) and figures are written to results/figures/.
"""
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib._mathtext as mathtext

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("NODE_TC_RESULTS", REPO / "results"))
OUT = RESULTS / "figures"
MM = 1 / 25.4

mpl.rcParams["savefig.dpi"] = 600          # resolution of rasterised layers (streamlines) inside the PDFs
mathtext.SHRINK_FACTOR = 0.85              # sub- and superscripts at 85 % (default 70 %) so they stay >= 5 pt

METHOD_COLOR = {"NODE-TC": "#2A78D6", "GBMTM": "#EB6834", "Grid-HMM": "#1BAF7A", "PACE k-means": "#EDA100",
                "DTW k-means": "#008300", "PACE-GMM": "#E87BA4", "HMM mixture": "#8A8984"}
METHOD_MARKER = {"NODE-TC": "o", "GBMTM": "s", "Grid-HMM": "^", "PACE k-means": "D", "DTW k-means": "v",
                 "PACE-GMM": "P", "HMM mixture": "X"}


def setup():
    """Arial 7 pt text, 6 pt ticks, 0.6 pt axes; TrueType fonts embedded in the PDF."""
    mpl.rcParams.update({
        "font.family": "Arial", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "axes.labelpad": 2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.handlelength": 1.4, "legend.borderaxespad": 0.2, "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
        "savefig.facecolor": "white", "figure.facecolor": "white"})


def axes_mm(fig, x, y_top, w, h):
    """Axes from millimetre coordinates measured from the top-left corner of the figure."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x * MM / fw, 1 - (y_top + h) * MM / fh, w * MM / fw, h * MM / fh])


def finish(fig, stem, width_mm=180.0, dpi=600, **savefig_kw):
    """Save the figure, rescale the PDF to width_mm and render the PNG: results/figures/<stem>.pdf and .png."""
    import pymupdf
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / f"_raw_{stem}.pdf"
    fig.savefig(raw, **savefig_kw)
    src = pymupdf.open(raw)
    r = src[0].rect
    s = width_mm / 25.4 * 72 / r.width
    out = pymupdf.open()
    pg = out.new_page(width=r.width * s, height=r.height * s)
    pg.show_pdf_page(pg.rect, src, 0)
    out.save(OUT / f"{stem}.pdf", garbage=3, deflate=True)
    pix = out[0].get_pixmap(dpi=dpi, alpha=False)
    pix.set_dpi(dpi, dpi)
    pix.save(OUT / f"{stem}.png")
    print(f"{stem}: {pg.rect.width / 72 * 25.4:.1f} x {pg.rect.height / 72 * 25.4:.1f} mm")
    out.close()
    src.close()
    raw.unlink()
