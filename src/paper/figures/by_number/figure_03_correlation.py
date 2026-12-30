"""Figure 3: Pearson correlation matrix of the parameters and the WQI.

Reads src/data/monthly_wqi_parameter_dataset.csv (written by src/paper/preprocessing/monthly.py)
and saves figures/paper_numbered/Figure_03_correlation.png and .pdf, with the values in
Figure_03_correlation_values.csv.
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
    "WQI_mean": "Water Quality Index",
}


# Save a figure as PNG and PDF and close it.
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


# Observed monthly panel: source of every data-description figure.
MONTHLY = pd.read_csv(ROOT / "src" / "data" / "monthly_wqi_parameter_dataset.csv", parse_dates=["Date"])


# Figure 3: Pearson correlation matrix of the parameters and WQI.
def fig_correlation():
    cols = PARAMS + ["WQI_mean"]
    corr = MONTHLY[cols].corr(method="pearson")
    OUT.mkdir(parents=True, exist_ok=True)
    corr.to_csv(OUT / "Figure_03_correlation_values.csv")
    n = len(cols)
    mask = np.triu(np.ones((n, n), bool), k=1)
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.72, 4.3))
    shown = np.ma.array(corr.values, mask=mask)
    im = ax.imshow(shown, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    names = [LABELS[c] for c in cols]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=40, ha="right"); ax.set_yticklabels(names)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Pearson correlation coefficient")
    cb.outline.set_linewidth(0.5)
    save(fig, "Figure_03_correlation")


fig_correlation()
