"""Figure 17: 2025 holdout sequences: persistence and the CatBoost models.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv)
and saves figures/paper_numbered/Figure_17_sequences_catboost.png and .pdf. The y-axis range is shared with Figure 18.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker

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
OBS = dict(color="black", marker="o", ls="-", lw=1.6, ms=3)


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


# Shared y-range so every panel of Figures 17 and 18 is on the same scale.
SEQ_YLIM = (np.floor(min(HOLD.Actual.min(), HOLD[TEMPORAL_ORDER].min().min()) / 10) * 10,
            np.ceil(max(HOLD.Actual.max(), HOLD[TEMPORAL_ORDER].max().max()) / 10) * 10)


# Two-column grid of n panels, hiding unused ones.
def grid_for(n, height_per_row):
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(DOUBLE, height_per_row * rows))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


# Figures 17/18: observed and forecast WQI per holdout sample, one panel per block.
def sequence_fig(models, name):
    blocks = [b for b in BLOCKS if b in set(HOLD.Block)]
    fig, axes = grid_for(len(blocks), 2.4)
    for i, (ax, b) in enumerate(zip(axes.flat, blocks)):
        g = HOLD[HOLD.Block == b].sort_values(["Date", "Location"])
        x = np.arange(1, len(g) + 1)
        ax.plot(x, g.Actual, label="Observed", **OBS, zorder=5)
        for m in models:
            st = STYLE[m]
            ax.plot(x, g[m], color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.6, lw=0.8,
                    label=LABELS[m])
        ax.set_ylabel("Water Quality Index")
        ax.set_ylim(SEQ_YLIM)  # same scale in every panel of both sequence figures
        ax.set_xlim(0.5, len(g) + 0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        panel_xlabel(ax, f"Holdout sample in date order, {b} (n = {len(g)})", i)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6)
    save(fig, name)


sequence_fig(['Persistence', 'KalmanPersistence', 'ParameterCatBoostDefault', 'ParameterCatBoostTuned', 'DirectCatBoost'], 'Figure_17_sequences_catboost')
