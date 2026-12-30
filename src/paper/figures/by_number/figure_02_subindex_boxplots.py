"""Figure 2: parameter sub-indices by block.

Reads src/data/monthly_wqi_parameter_dataset.csv (written by src/paper/preprocessing/monthly.py)
and saves figures/paper_numbered/Figure_02_subindex_boxplots.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


BLOCKS = ["Salem", "Ayodhiyapattanam", "Panamarathupatti", "Veerapandi", "Yercaud"]

COLORS = {
    "Salem": "#4472C4",
    "Ayodhiyapattanam": "#ED7D31",
    "Panamarathupatti": "#70AD47",
    "Veerapandi": "#8064A2",
    "Yercaud": "#17A2A4",
    "All five blocks": "#C00000",
}

PARAMS = ["pH_mean", "TDS_mean", "Hardness_mean", "Chloride_mean", "Fluoride_mean",
          "Alkalinity_mean", "Sulphate_mean", "Nitrate_mean"]

LABELS = {
    "pH_mean": "pH",
    "TDS_mean": "Total Dissolved Solids",
    "Hardness_mean": "Total Hardness",
    "Chloride_mean": "Chloride",
    "Fluoride_mean": "Fluoride",
    "Alkalinity_mean": "Total Alkalinity",
    "Sulphate_mean": "Sulphate",
    "Nitrate_mean": "Nitrate",
}
STANDARDS = {"pH_mean": (8.5, 7.0), "TDS_mean": (500, 0), "Hardness_mean": (200, 0),
             "Chloride_mean": (250, 0), "Fluoride_mean": (1.0, 0), "Alkalinity_mean": (200, 0),
             "Sulphate_mean": (200, 0), "Nitrate_mean": (45, 0)}
SUBINDEX_CAP = 300.0


# Panel letter "(a)", "(b)", ... for panel index i.
def letter(i: int) -> str:
    return f"({'ABCDEFGHIJKLMNOP'[i]})"


# Set the x label with the panel letter underneath.
def panel_xlabel(ax, text: str, i: int) -> None:
    """Axis label with the panel letter underneath it (as in both reference papers)."""
    ax.set_xlabel(f"{text}\n{letter(i)}" if text else letter(i))


# Save a figure as PNG and PDF and close it.
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


# Sub-index Q_n of a parameter (BIS limit, ideal value, capped at 300).
def subindex(values: pd.Series, param: str) -> pd.Series:
    sn, vi = STANDARDS[param]
    return (100.0 * (values - vi) / (sn - vi)).clip(0, SUBINDEX_CAP)


# Observed monthly panel: source of every data-description figure.
MONTHLY = pd.read_csv(ROOT / "src" / "data" / "monthly_wqi_parameter_dataset.csv", parse_dates=["Date"])


# Figure 2: sub-index box plots per block.
def fig_subindex_box():
    fig, axes = plt.subplots(3, 2, figsize=(DOUBLE, 7.2), sharey=True)
    groups = [(b, MONTHLY[MONTHLY.Block == b]) for b in BLOCKS] + [("All five blocks", MONTHLY)]
    names = [LABELS[p] for p in PARAMS]
    for i, (ax, (name, g)) in enumerate(zip(axes.flat, groups)):
        data = [subindex(g[p], p).dropna().values for p in PARAMS]
        color = COLORS[name]

        bp = ax.boxplot(
            data,
            widths=0.55,
            patch_artist=True,
            boxprops=dict(facecolor=color, edgecolor="black", lw=0.6),
            medianprops=dict(color="black", lw=1.0),
            whiskerprops=dict(color="black", lw=0.6),
            capprops=dict(color="black", lw=0.6),
            flierprops=dict(
                marker="o", ms=2, mfc="none", mec="black", mew=0.4
            )
        )

        for box in bp["boxes"]:
            box.set_alpha(0.35)

        ax.axhline(100, color="#444444", ls="--", lw=0.7)
        ax.set_xticks(range(1, 9))
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_ylabel("Sub-index (percent)")
        ax.set_ylim(-5, 310)
        panel_xlabel(ax, f"{name} (n = {len(g)} location-months)", i)
        ax.yaxis.set_tick_params(labelleft=True)
    fig.tight_layout(h_pad=0.8)
    save(fig, "Figure_02_subindex_boxplots")


fig_subindex_box()
