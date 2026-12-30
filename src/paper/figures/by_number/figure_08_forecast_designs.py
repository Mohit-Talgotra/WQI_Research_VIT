"""Figure 8: parameter-first and direct forecasting designs (a diagram; reads no data).

Saves figures/paper_numbered/Figure_08_forecast_designs.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"
DOUBLE = 180 / 25.4  # 180 mm manuscript width (in)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.4,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.02,
})


# Save a figure as PNG and PDF and close it.
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


# Draw a rounded text box (for the diagrams).
def box(ax, x, y, w, h, text, fc="white", fs=7.2, lw=0.7, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec="black", lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


# Draw an arrow between two points (for the diagrams).
def arrow(ax, x0, y0, x1, y1, lw=0.7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="black", mutation_scale=7,
                                shrinkA=0, shrinkB=0))


# Empty full-figure axes on a 0-1 grid for the diagrams.
def blank_axes(fig_w, fig_h):
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


# Figure 8: parameter-first vs direct design diagram.
def fig_forecast_design():
    fig, ax = blank_axes(DOUBLE, 3.0)
    grey = "#efefef"
    box(ax, 0.5, 0.9, 0.7, 0.12,
        "Features at each forecast origin (observed months only as targets)\n"
        "three most recent values of each parameter and of the index, months since each value,\n"
        "calendar terms, block and location, per-location Sen's slopes from training data", grey)
    xl, xr = 0.27, 0.73
    arrow(ax, 0.4, 0.84, xl, 0.735); arrow(ax, 0.6, 0.84, xr, 0.735)
    ax.text(xl, 0.775 + 0.0, "", ha="center")
    box(ax, xl, 0.68, 0.36, 0.1, "Parameter-first design\neight CatBoost regressors, one per parameter")
    box(ax, xl, 0.5, 0.36, 0.09, "Forecast concentrations of the\neight parameters")
    box(ax, xl, 0.33, 0.36, 0.09, "Water Quality Index formula\n(Equations 1 to 3)")
    box(ax, xr, 0.68, 0.36, 0.1, "Direct design\none CatBoost regressor")
    for x, a, b in [(xl, 0.63, 0.545), (xl, 0.455, 0.375), (xr, 0.63, 0.205)]:
        arrow(ax, x, a, x, b)
    arrow(ax, xl, 0.285, xl, 0.205)
    box(ax, 0.5, 0.15, 0.7, 0.1, "Forecast Water Quality Index, compared with persistence, seasonal mean,\n"
        "location mean, Generalised Additive Model and hierarchical state-space model", grey)
    save(fig, "Figure_08_forecast_designs")


fig_forecast_design()
