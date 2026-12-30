"""Figure 20: squared forecast errors on the 2025 holdout by block.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv)
and saves figures/paper_numbered/Figure_20_squared_errors.png and .pdf.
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


# Two-column grid of n panels, hiding unused ones.
def grid_for(n, height_per_row):
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(DOUBLE, height_per_row * rows))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


# Model label with line breaks, for crowded tick labels.
def short(m):
    return (LABELS[m].replace("Parameter-first CatBoost ", "Parameter-first\nCatBoost ")
            .replace("Persistence (last observation)", "Persistence\n(last observation)")
            .replace("Kalman persistence", "Kalman\npersistence")
            .replace("Generalised Additive Model", "Generalised\nAdditive Model")
            .replace("Hierarchical state-space model", "Hierarchical\nstate-space")
            .replace("Direct CatBoost", "Direct\nCatBoost").replace("Seasonal mean", "Seasonal\nmean")
            .replace("Location mean", "Location\nmean"))


# Figure 20: squared errors by block and forecaster (log scale).
def fig_sq_error_box():
    blocks = [b for b in BLOCKS if b in set(HOLD.Block)]
    groups = [(b, HOLD[HOLD.Block == b]) for b in blocks]
    fig, axes = grid_for(len(groups), 2.8)
    for i, (ax, (b, g)) in enumerate(zip(axes.flat, groups)):
        data = [((g[m] - g.Actual) ** 2).values for m in TEMPORAL_ORDER]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="black", lw=1.0),
                        whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                        flierprops=dict(marker="o", ms=2, mfc="none", mec="black", mew=0.4))
        for p, m in zip(bp["boxes"], TEMPORAL_ORDER):
            p.set(facecolor=STYLE[m]["color"], alpha=0.6, edgecolor="black", lw=0.6)
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(TEMPORAL_ORDER) + 1))
        ax.set_xticklabels([short(m) for m in TEMPORAL_ORDER], rotation=90, fontsize=6.4)
        ax.set_ylabel("Squared error (logarithmic scale)")
        ax.yaxis.set_tick_params(labelleft=True)
        panel_xlabel(ax, f"{b} (n = {len(g)})", i)
    fig.tight_layout(h_pad=0.6)
    save(fig, "Figure_20_squared_errors")


fig_sq_error_box()
