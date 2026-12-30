"""Figure 6: overall framework.

The counts in the boxes come from src/data/monthly_wqi_parameter_dataset.csv,
src/data/annual_salem_dataset.csv (build_annual_dataset.py) and the 2025 holdout prediction files (parameter_forecaster.py, gam_forecaster.py,
run_hierarchical_forecasting.py). Saves figures/paper_numbered/Figure_06_framework.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

TEMPORAL_ORDER = ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost",
                  "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]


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


# Wide table of 2025 holdout predictions for all nine forecasters, checked to cover the same rows.
def load_holdout() -> pd.DataFrame:
    keys = ["Date", "Block", "Location"]
    det = pd.read_csv(ROOT / "src" / "data" / "forecasting_parameters" / "holdout_predictions_detail.csv")
    gam = pd.read_csv(ROOT / "src" / "data" / "forecasting_gam" / "gam_holdout_predictions.csv")
    hss = pd.read_csv(ROOT / "reproducibility_results" / "hierarchical_state_space" / "hierarchical_holdout_predictions.csv")
    hss["model"] = "Hierarchical"
    long = pd.concat([det, gam, hss[det.columns]], ignore_index=True)
    long = long[long.model.isin(TEMPORAL_ORDER)]
    long["Date"] = pd.to_datetime(long["Date"])
    wide = long.pivot_table(index=keys, columns="model", values="Predicted_WQI").reset_index()
    actual = long.groupby(keys)["Actual_WQI"].agg(["min", "max"]).reset_index()
    # All prediction files must agree on the observed values.
    assert np.allclose(actual["min"], actual["max"]), "actual values disagree across files"
    wide = wide.merge(actual.rename(columns={"min": "Actual"})[keys + ["Actual"]], on=keys)
    assert wide[TEMPORAL_ORDER].notna().all().all(), "models were scored on different holdout rows"
    return wide.sort_values(["Block", "Date", "Location"]).reset_index(drop=True)


HOLD = load_holdout()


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


# Figure 6: overall framework diagram (counts read from the data).
def fig_framework():
    fig, ax = blank_axes(DOUBLE, 5.0)
    grey = "#efefef"
    W = 0.42
    box(ax, 0.5, 0.94, W, 0.07, "Raw laboratory workbooks\nfive blocks of Salem District, 2022 to 2025", grey)
    box(ax, 0.5, 0.83, W, 0.08, "Ingestion and cleaning\nheader detection, column harmonisation,\ndate checks, numeric coercion")
    box(ax, 0.5, 0.715, W, 0.07, "Record-level Water Quality Index\nBureau of Indian Standards limits, sub-index cap of 300")
    n_loc = MONTHLY.groupby(["Block", "Location"]).ngroups
    box(ax, 0.5, 0.605, W, 0.07, f"Monthly location panel\n{n_loc} locations, {len(MONTHLY)} observed location-months", grey)
    for y0, y1 in [(0.905, 0.87), (0.79, 0.75), (0.68, 0.64)]:
        arrow(ax, 0.5, y0, 0.5, y1)
    # side branches
    box(ax, 0.13, 0.605, 0.22, 0.09, "Exploratory analysis\ndistributions, correlation,\nsparsity, autocorrelation")
    box(ax, 0.87, 0.605, 0.22, 0.09, "Trend analysis\nMann-Kendall test, Sen's slope,\nmixed-effects models")
    arrow(ax, 0.29, 0.605, 0.24, 0.605); arrow(ax, 0.71, 0.605, 0.76, 0.605)
    # three evaluation tracks, each compared with naive baselines
    annual = pd.read_csv(ROOT / "src" / "data" / "annual_salem_dataset.csv")
    n_st = annual.Place.nunique()
    ys = 0.37
    xs = [0.17, 0.5, 0.83]
    texts = [f"Track 1: spatial generalisation\nleave-one-location-out validation\n{n_st} Salem-block stations,\n{len(annual)} location-years",
             "Track 2: temporal holdout\nannual location values\ntrain 2022 and 2023\ntest 2024",
             "Track 3: forecasting holdout\ncausal gap filling and lag features\ntrain to December 2024\n"
             f"test on {len(HOLD)} observed rows of 2025"]
    ax.plot([xs[0], xs[2]], [0.505, 0.505], color="black", lw=0.7)
    ax.plot([0.5, 0.5], [0.57, 0.505], color="black", lw=0.7)
    for x, txt in zip(xs, texts):
        arrow(ax, x, 0.505, x, ys + 0.075)
        box(ax, x, ys, 0.3, 0.15, txt)
        arrow(ax, x, ys - 0.075, x, 0.19)
    ax.plot([xs[0], xs[2]], [0.19, 0.19], color="black", lw=0.7)
    arrow(ax, 0.5, 0.19, 0.5, 0.15)
    box(ax, 0.5, 0.095, 0.62, 0.1, "Evaluation against naive baselines\nRoot Mean Squared Error, Mean Absolute Error, "
        "Coefficient of Determination,\nlocation-block bootstrap intervals, Shapley additive explanations", grey)
    save(fig, "Figure_06_framework")


fig_framework()
