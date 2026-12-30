"""Figure 19: predicted against observed WQI on the 2025 holdout.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv)
and saves figures/paper_numbered/Figure_19_2025_crossplots.png and .pdf.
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


TEMPORAL_ORDER = ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost",
                  "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]

LABELS = {
    "Persistence": "Persistence (last observation)",
    "KalmanPersistence": "Kalman persistence",
    "ParameterCatBoostDefault": "Parameter-first CatBoost (default)",
    "ParameterCatBoostTuned": "Parameter-first CatBoost (tuned)",
    "DirectCatBoost": "Direct CatBoost",
    "GAM": "Generalised Additive Model",
    "Hierarchical": "Hierarchical state-space model",
    "SeasonalMean": "Seasonal mean",
    "LocationMean": "Location mean",
}

# Fixed style per model, readable in greyscale (colour + marker + line style)
STYLE = {
    # temporal forecasting models (Okabe-Ito palette)
    "Persistence": dict(color="#E69F00", marker="s", ls="--"),
    "KalmanPersistence": dict(color="#B15928", marker="h", ls="--"),
    "ParameterCatBoostDefault": dict(color="#0072B2", marker="o", ls="-"),
    "ParameterCatBoostTuned": dict(color="#56B4E9", marker="^", ls="-."),
    "DirectCatBoost": dict(color="#D55E00", marker="D", ls=":"),
    "GAM": dict(color="#009E73", marker="v", ls="-"),
    "Hierarchical": dict(color="#CC79A7", marker="P", ls="--"),
    "SeasonalMean": dict(color="#999999", marker="x", ls=":"),
    "LocationMean": dict(color="#8C564B", marker="*", ls="-."),
}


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


# One predicted-vs-observed panel with the 1:1 line.
def crossplot(ax, actual, pred, key, i, lim, xlabel="Observed Water Quality Index"):
    st = STYLE[key]
    ax.plot(lim, lim, color="black", ls="--", lw=0.7)
    ax.scatter(actual, pred, s=11, marker=st["marker"], color=st["color"], edgecolors="black",
               linewidths=0.3, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_ylabel("Predicted Water Quality Index")
    panel_xlabel(ax, f"{xlabel}\n{LABELS[key]}", i)


# Figure 19: predicted vs observed for each forecaster.
def fig_2025_crossplots():
    lim = (0, 160)
    fig, axes = plt.subplots(3, 3, figsize=(DOUBLE, 7.0))
    for i, (ax, m) in enumerate(zip(axes.flat, TEMPORAL_ORDER)):
        crossplot(ax, HOLD.Actual, HOLD[m].clip(*lim), m, i, lim)
        if i % 3:
            ax.set_ylabel("")
    fig.tight_layout(h_pad=1.2, w_pad=0.4)
    save(fig, "Figure_19_2025_crossplots")


fig_2025_crossplots()
