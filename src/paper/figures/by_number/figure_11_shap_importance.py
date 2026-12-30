"""SHAP figure: mean absolute SHAP value of each feature for the Random Forest, with 95%
bootstrap intervals, on a logarithmic axis (paper Figure 11).

Reads reproducibility_results/shap_bootstrap_ci.csv (shap_attribution.py) and saves
figures/paper_numbered/Figure_11_shap_importance.png and .pdf.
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


# Panel letter "(a)", "(b)", ... for panel index i.
def letter(i: int) -> str:
    return f"({'abcdefghijklmnop'[i]})"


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


NAMES = {"F": "Fluoride", "Year": "Year", "pH": "pH", "TDS": "Total Dissolved Solids", "Nitrates": "Nitrate",
         "Sulphates": "Sulphate", "Total Hardness": "Total Hardness", "Total Alkalinity": "Total Alkalinity",
         "Cl": "Chloride"}
s = pd.read_csv(need(ROOT / "reproducibility_results" / "shap_bootstrap_ci.csv",
                     "src/paper/analysis/annual/shap_attribution.py")).sort_values("mean_abs_shap")
fig, ax = plt.subplots(figsize=(4.5, 3.9))
y = np.arange(len(s))
# Bars are the mean |SHAP|; whiskers the 2.5th and 97.5th bootstrap percentiles.
# Use a distinct colour for each feature
FEATURE_COLORS = {
    "F": "#882255",                 # Fluoride - Burgundy
    "Year": "#332288",              # Year - Dark purple
    "pH": "#117733",                # pH - Green
    "TDS": "#4477AA",               # TDS - Blue
    "Nitrates": "#CC6677",          # Nitrate - Rose
    "Sulphates": "#AA4499",         # Sulphate - Purple
    "Total Hardness": "#DDCC77",    # Total Hardness - Yellow
    "Total Alkalinity": "#44AA99",  # Total Alkalinity - Teal
    "Cl": "#999933",                # Chloride - Olive
}

colors = [FEATURE_COLORS[f] for f in s.feature]

ax.barh(y, s.mean_abs_shap, color=colors, height=0.6)
ax.errorbar(s.mean_abs_shap, y, xerr=[s.mean_abs_shap - s["ci_2.5"], s["ci_97.5"] - s.mean_abs_shap],
            fmt="none", ecolor="black", elinewidth=0.6, capsize=1.8)
ax.set_yticks(y); ax.set_yticklabels([NAMES[f] for f in s.feature])
ax.set_xscale("log")
ax.set_xlabel("Mean absolute Shapley additive explanation value\n(Water Quality Index units, logarithmic scale)")
save(fig, "Figure_11_shap_importance")
