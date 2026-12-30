"""Figure 16: 2025-holdout RMSE (with 95% location-block bootstrap intervals) and R2 of every forecaster.

Reads the 2025 holdout predictions (src/data/forecasting_parameters/holdout_predictions_detail.csv,
src/data/forecasting_gam/gam_holdout_predictions.csv and
reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv) and the
bootstrap intervals in reproducibility_results/holdout_bootstrap_ci.csv (paired_bootstrap.py).
Saves figures/paper_numbered/Figure_16_holdout_benchmark.png, .tiff and .pdf, with the values in
Figure_16_holdout_benchmark_values.csv. No values are typed in by hand.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"
NAME = "Figure_16_holdout_benchmark"
DOUBLE = 180 / 25.4  # 180 mm manuscript width (in)

TEMPORAL_ORDER = ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned",
                  "DirectCatBoost", "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]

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
d.to_csv(OUT / f"{NAME}_values.csv", index=False)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.7,
})

# Created at the size it is placed in the manuscript, so fonts are not rescaled.
fig, ax = plt.subplots(figsize=(DOUBLE, 4.2), layout="constrained")

for i, r in d.iterrows():
    ax.barh(i, r.rmse, color=MODEL_COLORS[r.model], edgecolor="black",
            linewidth=0.5, height=0.62, alpha=0.85, zorder=2)
    # 95% location-block bootstrap confidence intervals
    ax.errorbar(r.rmse, i, xerr=[[r.rmse - r.ci_lo], [r.ci_hi - r.rmse]], fmt="none",
                ecolor="#333333", elinewidth=0.9, capsize=3, capthick=0.9, zorder=3)
    ax.annotate(f"RMSE {r.rmse:.2f}\nR² {r.r2:.3f}", xy=(max(r.ci_hi, r.rmse), i),
                xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                linespacing=1.0)

ax.set_yticks(range(len(d)))
ax.set_yticklabels([LABELS[m] for m in d.model])
ax.invert_yaxis()
ax.set_xlim(0, d.ci_hi.max() * 1.25)
ax.set_xlabel("RMSE on the 2025 holdout (95% bootstrap interval)")
ax.grid(axis="x", color="#D9D9D9", linestyle=":", linewidth=0.6, alpha=0.8)
ax.set_axisbelow(True)

legend_elements = [
    Patch(facecolor=color, edgecolor="black", label=label)
    for color, label in [("#A6A6A6", "Baseline models"), ("#4472C4", "CatBoost models"),
                         ("#ED7D31", "GAM"), ("#70AD47", "Hierarchical model")]
]
fig.legend(handles=legend_elements, loc="outside lower center", ncol=4, fontsize=7, frameon=False)

# No bbox_inches="tight": the saved width stays exactly 180 mm (2,126 px at 300 DPI).
fig.savefig(OUT / f"{NAME}.png", dpi=300)
fig.savefig(OUT / f"{NAME}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(OUT / f"{NAME}.pdf")
plt.close(fig)
print("saved", (OUT / NAME).relative_to(ROOT))