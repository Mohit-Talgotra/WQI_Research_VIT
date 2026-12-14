"""Figure 16: 2025-holdout RMSE (with 95% location-block bootstrap intervals) and R2 of every forecaster.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv) and the
bootstrap intervals in reproducibility_results/holdout_bootstrap_ci.csv (paired_bootstrap.py).
Saves figures/paper_numbered/Figure_16_holdout_benchmark.png, with the values in
Figure_16_holdout_benchmark_values.csv. No values are typed in by hand.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"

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

MODEL_COLORS = {
    "Persistence": "#A6A6A6",
    "KalmanPersistence": "#A6A6A6",
    "SeasonalMean": "#A6A6A6",
    "LocationMean": "#A6A6A6",

    "ParameterCatBoostDefault": "#4472C4",
    "ParameterCatBoostTuned": "#4472C4",
    "DirectCatBoost": "#4472C4",

    "GAM": "#ED7D31",
    "Hierarchical": "#70AD47",
}

# Wide table of 2025 holdout predictions for all nine forecasters, checked to cover the same rows.
def load_holdout() -> pd.DataFrame:
    """One row per holdout location-month: the observed WQI and every model's forecast."""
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
    return wide


hold = load_holdout()
ci = pd.read_csv(ROOT / "reproducibility_results" / "holdout_bootstrap_ci.csv").set_index("model")
sst = ((hold.Actual - hold.Actual.mean()) ** 2).sum()
rows = []
for m in TEMPORAL_ORDER:
    e = hold[m] - hold.Actual
    rmse, r2 = np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / sst
    # Cross-check: the RMSE drawn here equals the one in the bootstrap file.
    assert abs(ci.loc[m, "rmse"] - rmse) < 1e-6, f"{m}: RMSE differs from the bootstrap file"
    rows.append(dict(model=m, rmse=rmse, r2=r2, ci_lo=ci.loc[m, "ci_2.5"], ci_hi=ci.loc[m, "ci_97.5"]))
d = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
OUT.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT / "Figure_16_holdout_benchmark_values.csv", index=False)


from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.7,
})

fig, ax = plt.subplots(figsize=(10, 5.5))

for i, r in d.iterrows():

    color = MODEL_COLORS[r.model]

    # RMSE bars
    ax.barh(
        i,
        r.rmse,
        color=color,
        edgecolor="black",
        linewidth=0.5,
        height=0.62,
        alpha=0.85,
        zorder=2,
    )

    # 95% location-block bootstrap confidence intervals
    ax.errorbar(
        r.rmse,
        i,
        xerr=[[r.rmse - r.ci_lo], [r.ci_hi - r.rmse]],
        fmt="none",
        ecolor="#333333",
        elinewidth=0.9,
        capsize=3,
        capthick=0.9,
        zorder=3,
    )

    # RMSE and R² annotations
    ax.text(
        max(r.ci_hi, r.rmse) + 0.4,
        i,
        f"RMSE {r.rmse:.2f}  (R² {r.r2:.3f})",
        va="center",
        fontsize=8,
    )

ax.set_yticks(range(len(d)))
ax.set_yticklabels([LABELS[m] for m in d.model])
ax.invert_yaxis()

ax.set_xlim(0, d.ci_hi.max() * 1.35)

ax.set_xlabel(
    "Root Mean Squared Error on the 2025 holdout "
    "(95% location-block bootstrap interval)"
)

ax.set_title(
    "2025 Holdout Forecasting Performance",
    fontsize=10,
    pad=12,
)

# Subtle vertical gridlines
ax.grid(
    axis="x",
    color="#D9D9D9",
    linestyle=":",
    linewidth=0.6,
    alpha=0.8,
    zorder=0,
)

ax.set_axisbelow(True)

# Model category legend
legend_elements = [
    Patch(facecolor="#A6A6A6", edgecolor="black",
          label="Baseline models"),
    Patch(facecolor="#4472C4", edgecolor="black",
          label="CatBoost models"),
    Patch(facecolor="#ED7D31", edgecolor="black",
          label="GAM"),
    Patch(facecolor="#70AD47", edgecolor="black",
          label="Hierarchical model"),
]

ax.legend(
    handles=legend_elements,
    loc="upper right",
    fontsize=8,
    frameon=True,
    edgecolor="#CCCCCC",
)

fig.tight_layout()

fig.savefig(
    OUT / "Figure_16_holdout_benchmark.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    OUT / "Figure_16_holdout_benchmark.pdf",
    bbox_inches="tight",
)

plt.close(fig)
print("saved Figure_16_holdout_benchmark.png and .pdf")
