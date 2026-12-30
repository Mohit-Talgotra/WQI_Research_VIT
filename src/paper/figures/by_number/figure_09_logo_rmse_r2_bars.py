"""LOGO figure: mean-fold and pooled RMSE, and pooled R2, of each model under
leave-one-location-out validation on the 14 Salem-block stations (paper Figure 9).

Reads reproducibility_results/table_06_logo_cv/logo_model_comparison.csv (logo_knn_gb.py) and saves
figures/paper_numbered/Figure_09_logo_rmse_r2_bars.png and .pdf, with the values in
Figure_09_logo_rmse_r2_values.csv. The two linear models are left out: they recover the index formula
exactly (Section 4.2.1).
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


ORDER = ["KNN", "KNN_param", "GradientBoosting", "RandomForest", "MeanBaseline"]
s = pd.read_csv(need(ROOT / "reproducibility_results" / "table_06_logo_cv" / "logo_model_comparison.csv",
                     "src/paper/analysis/annual/logo_knn_gb.py")).set_index("model").loc[ORDER]
OUT.mkdir(parents=True, exist_ok=True)
s[["mean_rmse", "pooled_rmse", "pooled_r2"]].to_csv(OUT / "Figure_09_logo_rmse_r2_values.csv")
names = ["K-Nearest\nNeighbours\n(parameters\nand year)", "K-Nearest\nNeighbours\n(parameters\nonly)",
         "Gradient\nBoosting", "Random\nForest", "Training\nmean"]
x = np.arange(len(ORDER))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 3.0))

# (a) RMSE averaged over held-out stations next to RMSE over all held-out location-years.
for i, model in enumerate(ORDER):
    a1.bar(
        x[i] - 0.19,
        s.loc[model, "mean_rmse"],
        0.38,
        color=STYLE[model]["color"],
        label=LABELS[model] + " (mean)"
    )
    a1.bar(
        x[i] + 0.19,
        s.loc[model, "pooled_rmse"],
        0.38,
        color=STYLE[model]["color"],
        alpha=0.5
    )

a1.set_ylabel("Root Mean Squared Error")
a1.legend(loc="upper left")

# (b) Pooled R2; the training mean sits near zero by construction.
for i, model in enumerate(ORDER):
    a2.bar(
        x[i],
        s.loc[model, "pooled_r2"],
        0.5,
        color=STYLE[model]["color"]
    )

a2.axhline(0, color="black", lw=0.6)
a2.set_ylabel("Coefficient of Determination (pooled)")
a2.set_ylim(min(-0.2, s.pooled_r2.min() - 0.05), 1.0)

for i, a in enumerate((a1, a2)):
    a.set_xticks(x); a.set_xticklabels(names, fontsize=6.6)
    panel_xlabel(a, "", i)
fig.tight_layout(w_pad=1.5)
save(fig, "Figure_09_logo_rmse_r2_bars")
