"""Paper Figure 11: 2025-holdout RMSE (and R2) of every forecaster.

Reads figures/paper_v2/F24_2025_values.csv, which generate_paper_figures.py computes
from the holdout prediction files, so run that script first (run_all.py does).
No values are typed in by hand.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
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

d = pd.read_csv(ROOT / "figures/paper_v2/F24_2025_values.csv").sort_values("rmse").reset_index(drop=True)
plt.rcParams["font.family"] = "serif"
fig, ax = plt.subplots(figsize=(10, 5.5))
for i, r in d.iterrows():
    base = r.model in ("Persistence", "KalmanPersistence")
    ax.barh(i, r.rmse, color="#bdbdbd" if base else "#4d4d4d", edgecolor="black", height=0.62)
    ax.errorbar(r.rmse, i, xerr=[[r.rmse - r.ci_lo], [r.ci_hi - r.rmse]], fmt="none", ecolor="black", capsize=2)
    ax.text(max(r.ci_hi, r.rmse) + 0.4, i, f"RMSE {r.rmse:.2f}  (R² {r.r2:.3f})", va="center", fontsize=10)
ax.set_yticks(range(len(d)))
ax.set_yticklabels([LABELS[m] for m in d.model])
ax.invert_yaxis()
ax.set_xlim(0, d.ci_hi.max() * 1.35)
ax.set_xlabel("Root Mean Squared Error on the 2025 holdout (95% location-block bootstrap interval)")
ax.grid(axis="x", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(ROOT / "figures/fig7_corrected_leakage_fix.png", dpi=300)
print("saved figures/fig7_corrected_leakage_fix.png")
