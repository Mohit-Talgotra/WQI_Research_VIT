"""Supplementary figure: RMSE (with 95% location-block bootstrap intervals) and R2 of every
forecaster on the 2025 holdout.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv)
and reproducibility_results/holdout_bootstrap_ci.csv (paired_bootstrap.py), and saves
figures/paper_numbered/Supplementary_2025_rmse_r2_bars.png and .pdf, with the values in
Supplementary_2025_rmse_r2_values.csv.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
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
TWO_TONE = ("#4d4d4d", "#bdbdbd")  # Han-style plain bars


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


# Model label with line breaks, for crowded tick labels.
def short(m):
    return (LABELS[m].replace("Parameter-first CatBoost ", "Parameter-first\nCatBoost ")
            .replace("Persistence (last observation)", "Persistence\n(last observation)")
            .replace("Kalman persistence", "Kalman\npersistence")
            .replace("Generalised Additive Model", "Generalised\nAdditive Model")
            .replace("Hierarchical state-space model", "Hierarchical\nstate-space")
            .replace("Direct CatBoost", "Direct\nCatBoost").replace("Seasonal mean", "Seasonal\nmean")
            .replace("Location mean", "Location\nmean"))


# Supplementary RMSE/R2 bars; also writes the plotted values to Supplementary_2025_rmse_r2_values.csv.
def fig_2025_bars():
    # RMSE and R2 of one model on the holdout.
    def metrics(m):
        e = HOLD[m] - HOLD.Actual
        sst = ((HOLD.Actual - HOLD.Actual.mean()) ** 2).sum()
        return np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / sst
    ci = pd.read_csv(ROOT / "reproducibility_results" / "holdout_bootstrap_ci.csv").set_index("model")
    rows = []
    for m in TEMPORAL_ORDER:
        r, r2 = metrics(m)
        lo, hi = (ci.loc[m, "ci_2.5"], ci.loc[m, "ci_97.5"]) if m in ci.index else (np.nan, np.nan)
        if m in ci.index:
            # Cross-check: the RMSE drawn here equals the one in the bootstrap file.
            assert abs(ci.loc[m, "rmse"] - r) < 1e-6
        rows.append(dict(model=m, rmse=r, r2=r2, ci_lo=lo, ci_hi=hi))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "Supplementary_2025_rmse_r2_values.csv", index=False)
    d = d.sort_values("rmse").reset_index(drop=True)
    x = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.9))
    
    # Individual color for each forecasting model
    bar_colors = [STYLE[m]["color"] for m in d.model]

    # Two-panel comparison
    a1.bar(
        x, d.rmse, 0.6,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
        zorder=2,
    )

    # 95% location-block bootstrap intervals
    has = d.ci_lo.notna()

    a1.errorbar(
        x[has],
        d.rmse[has],
        yerr=[
            d.rmse[has] - d.ci_lo[has],
            d.ci_hi[has] - d.rmse[has],
        ],
        fmt="none",
        ecolor="#333333",
        elinewidth=0.8,
        capsize=2.5,
        capthick=0.8,
        zorder=3,
    )

    a1.set_ylabel("Root Mean Squared Error")

    # R² comparison
    a2.bar(
        x, d.r2, 0.6,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.4,
        alpha=0.85,
        zorder=2,
    )

    a2.axhline(0, color="#444444", lw=0.7, zorder=3)
    a2.set_ylabel("Coefficient of Determination")

    # Subtle gridlines
    for a in (a1, a2):
        a.set_axisbelow(True)
        a.grid(
            axis="y",
            color="#D9D9D9",
            linestyle=":",
            linewidth=0.5,
            alpha=0.8,
        )

    a2.set_ylabel("Coefficient of Determination")
    for i, a in enumerate((a1, a2)):
        a.set_xticks(x); a.set_xticklabels([short(m) for m in d.model], rotation=90, fontsize=6.4)
        panel_xlabel(a, "", i)
    fig.tight_layout(w_pad=1.5)
    save(fig, "Supplementary_2025_rmse_r2_bars")


fig_2025_bars()
