"""2024 holdout figure: predicted against observed annual WQI for each model trained on
2022-2023 and tested on 2024, with the 1:1 line (paper Figure 15).

Reads reproducibility_results/table_07_temporal_holdout/temporal_holdout_predictions.csv
(temporal_holdout.py) and saves figures/paper_numbered/Figure_15_2024_holdout_crossplots.png and .pdf.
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


ORDER = ["GradientBoosting", "KNN", "RandomForest", "LinearRegression"]
LABELS["KNN"] = "K-Nearest Neighbours"
t = pd.read_csv(need(ROOT / "reproducibility_results" / "table_07_temporal_holdout" / "temporal_holdout_predictions.csv",
                     "src/paper/analysis/annual/temporal_holdout.py"))
lim = (20, 80)
# Every point must fall inside the shared axis range.
assert t[t.model.isin(ORDER)].Actual_WQI.between(*lim).all() and t[t.model.isin(ORDER)].Predicted_WQI.between(*lim).all()
fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.45))
for i, (ax, m) in enumerate(zip(axes, ORDER)):
    g = t[t.model == m]
    ax.plot(lim, lim, color="black", ls="--", lw=0.7)
    ax.scatter(g.Actual_WQI, g.Predicted_WQI, s=11, marker=STYLE[m]["marker"], color=STYLE[m]["color"],
               edgecolors="black", linewidths=0.3, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_ylabel("Predicted Water Quality Index" if i == 0 else "")
    panel_xlabel(ax, f"Observed Water Quality Index\n{LABELS[m]}", i)
fig.tight_layout(w_pad=0.6)
save(fig, "Figure_15_2024_holdout_crossplots")
