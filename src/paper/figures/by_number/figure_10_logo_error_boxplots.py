"""LOGO figure: RMSE per held-out station for each model, as box plots with the stations as
points, on a logarithmic axis (paper Figure 10).

Reads reproducibility_results/table_06_logo_cv/fold_details_<model>.csv (logo_knn_gb.py) and saves
figures/paper_numbered/Figure_10_logo_error_boxplots.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"
DOUBLE = 7.16  # IEEE double column (in)
SINGLE = 3.5  # IEEE single column (in)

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
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


LABELS = {
    "KNN": "K-Nearest Neighbours (parameters and year)",
    "KNN_param": "K-Nearest Neighbours (parameters only)",
    "GradientBoosting": "Gradient Boosting",
    "RandomForest": "Random Forest",
    "LinearRegression": "Linear Regression",
    "MeanBaseline": "Training mean",
}

# Fixed style per model, readable in greyscale (colour + marker)
STYLE = {
    "KNN": dict(color="#332288", marker="o"),
    "KNN_param": dict(color="#6F62C4", marker="o"),
    "GradientBoosting": dict(color="#882255", marker="s"),
    "RandomForest": dict(color="#117733", marker="^"),
    "LinearRegression": dict(color="#B8A14A", marker="D"),
    "MeanBaseline": dict(color="#AAAAAA", marker="x"),
}
TWO_TONE = ("#4d4d4d", "#bdbdbd")  # Han-style plain bars


# Panel letter "(a)", "(b)", ... for panel index i.
def letter(i: int) -> str:
    return f"({'ABCDEFGHIJKLMNOP'[i]})"


# Set the x label with the panel letter underneath.
def panel_xlabel(ax, text: str, i: int) -> None:
    ax.set_xlabel(f"{text}\n{letter(i)}" if text else letter(i))


# Save a figure as PNG and PDF and close it.
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


# Stop with the name of the script that makes a missing result file.
def need(path: Path, made_by: str) -> Path:
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")
    return path


PLOT = ["KNN", "GradientBoosting", "RandomForest", "MeanBaseline"]
fold = {m: pd.read_csv(need(ROOT / "reproducibility_results" / "table_06_logo_cv" / f"fold_details_{m}.csv",
                            "src/paper/analysis/annual/logo_knn_gb.py")) for m in PLOT}
fig, ax = plt.subplots(figsize=(4.5, 3.9))
data = [fold[m].rmse.values for m in PLOT]
bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                flierprops=dict(marker="o", ms=3, mfc="none", mec="black", mew=0.5))
for p, m in zip(bp["boxes"], PLOT):
    p.set(facecolor=STYLE[m]["color"], alpha=0.55, edgecolor="black", lw=0.6)
# One point per held-out station, spread sideways so they do not overlap.
for j, d in enumerate(data, start=1):
    ax.plot(np.full(len(d), j) + np.linspace(-0.12, 0.12, len(d)), d, "o", ms=2, color="black", alpha=0.7)
ax.set_yscale("log")
ax.set_xticks(range(1, len(PLOT) + 1))
ax.set_xticklabels([LABELS[m].replace(" (", "\n(").replace("K-Nearest ", "K-Nearest\n") for m in PLOT], fontsize=6.6)
ax.set_ylabel("Root Mean Squared Error per held-out location\n(logarithmic scale)")
save(fig, "Figure_10_logo_error_boxplots")
