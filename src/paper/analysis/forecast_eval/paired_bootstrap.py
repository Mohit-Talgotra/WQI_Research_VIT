"""2025 holdout: RMSE with location-block bootstrap intervals, and paired differences
against both persistence baselines (paper Table 12).

Resampling unit: a location (Block|Location), drawn with replacement, carrying all of
its holdout rows, so a location's correlated errors move together.
Outputs (reproducibility_results/):
  holdout_bootstrap_ci.csv                      RMSE and 95% interval per model (2,000 draws)
  holdout_paired_bootstrap_vs_persistence.csv   RMSE difference vs naive persistence (5,000 draws)
  holdout_paired_bootstrap_vs_kalman_persistence.csv   same vs Kalman persistence
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "reproducibility_results"
KEY = ["Block", "Location", "Date"]


def load_squared_errors() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "src/data/forecasting_parameters/holdout_predictions_detail.csv")
    g = pd.read_csv(ROOT / "src/data/forecasting_gam/gam_holdout_predictions.csv")
    h = pd.read_csv(ROOT / "reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv")
    df = pd.concat([a, g, h], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df["se"] = (df["Actual_WQI"] - df["Predicted_WQI"]) ** 2
    wide = df.pivot_table(index=KEY, columns="model", values="se")
    if wide.isna().any().any():
        raise ValueError("Models were scored on different holdout rows")
    return wide


def location_index(wide: pd.DataFrame) -> list[np.ndarray]:
    keys = (wide.index.get_level_values("Block") + "|" + wide.index.get_level_values("Location")).to_numpy()
    return [np.where(keys == k)[0] for k in np.unique(keys)]


def main() -> None:
    wide = load_squared_errors()
    groups = location_index(wide)
    m = wide.to_numpy()
    cols = list(wide.columns)
    point = np.sqrt(m.mean(axis=0))
    print(f"holdout rows {len(wide)}, locations {len(groups)}, models {cols}")

    rng = np.random.default_rng(42)
    boot = np.empty((2000, len(cols)))
    for i in range(len(boot)):
        rows = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot[i] = np.sqrt(m[rows].mean(axis=0))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    ci = pd.DataFrame({"model": cols, "rmse": point, "ci_2.5": lo, "ci_97.5": hi,
                       "n_rows": len(wide), "n_locations": len(groups)}).sort_values("rmse")
    ci.to_csv(OUT / "holdout_bootstrap_ci.csv", index=False)
    print(ci.round(3).to_string(index=False))

    for baseline, name in [("Persistence", "holdout_paired_bootstrap_vs_persistence.csv"),
                           ("KalmanPersistence", "holdout_paired_bootstrap_vs_kalman_persistence.csv")]:
        rng = np.random.default_rng(42)
        b = cols.index(baseline)
        diff = np.empty((5000, len(cols)))
        for i in range(len(diff)):
            rows = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            r = np.sqrt(m[rows].mean(axis=0))
            diff[i] = r - r[b]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
        out = pd.DataFrame({"model": cols, "rmse": point, "baseline": baseline, "baseline_rmse": point[b],
                            "delta_rmse": point - point[b], "ci_lo": lo, "ci_hi": hi})
        out = out[out["model"] != baseline].sort_values("rmse")
        out["ci_excludes_0"] = (out["ci_lo"] > 0) | (out["ci_hi"] < 0)
        out.to_csv(OUT / name, index=False)
        print(f"\nvs {baseline}\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
