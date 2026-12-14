"""2025 holdout: RMSE with location-block bootstrap intervals, and paired differences
against both persistence baselines (paper Table 10).

Resampling unit: a location (Block|Location), drawn with replacement, carrying all of
its holdout rows, so a location's correlated errors move together.
Paired comparisons carry a two-sided bootstrap p-value and a Holm-adjusted p-value
(family = every model compared with that baseline), added 2026-12-03.
Outputs (reproducibility_results/):
  holdout_bootstrap_ci.csv                           RMSE, MAE, R2 and 95% interval per model (2,000 draws)
  holdout_paired_bootstrap_vs_persistence.csv        RMSE difference vs naive persistence (5,000 draws)
  holdout_paired_bootstrap_vs_kalman_persistence.csv same vs Kalman persistence
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "reproducibility_results"
KEY = ["Block", "Location", "Date"]


# Load holdout predictions of all nine forecasters into one long table.
def load_predictions() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "src/data/forecasting_parameters/holdout_predictions_detail.csv")
    g = pd.read_csv(ROOT / "src/data/forecasting_gam/gam_holdout_predictions.csv")
    h = pd.read_csv(ROOT / "reproducibility_results/hierarchical_state_space/hierarchical_holdout_predictions.csv")
    df = pd.concat([a, g, h], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    return df


# Holm step-down adjustment of a set of p-values.
def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


# Location-block bootstrap: RMSE intervals per model and paired RMSE differences vs each persistence baseline.
def run(df: pd.DataFrame, suffix: str) -> None:
    wide = df.assign(se=(df["Actual_WQI"] - df["Predicted_WQI"]) ** 2).pivot_table(index=KEY, columns="model", values="se")
    if wide.isna().any().any():
        raise ValueError("Models were scored on different holdout rows")
    keys = (wide.index.get_level_values("Block") + "|" + wide.index.get_level_values("Location")).to_numpy()
    # Resampling unit is a whole location, so its correlated errors stay together.
    groups = [np.where(keys == k)[0] for k in np.unique(keys)]
    m = wide.to_numpy()
    cols = list(wide.columns)
    point = np.sqrt(m.mean(axis=0))
    print(f"\n[{suffix or 'all rows'}] holdout rows {len(wide)}, locations {len(groups)}")

    # One bootstrap sample: locations drawn with replacement, carrying all their rows.
    def draw(rng):
        return np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])

    rng = np.random.default_rng(42)
    boot = np.array([np.sqrt(m[draw(rng)].mean(axis=0)) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    per_model = df.groupby("model").apply(lambda g: pd.Series({
        "mae": (g["Actual_WQI"] - g["Predicted_WQI"]).abs().mean(),
        "r2": 1 - ((g["Actual_WQI"] - g["Predicted_WQI"]) ** 2).sum() / ((g["Actual_WQI"] - g["Actual_WQI"].mean()) ** 2).sum()}))
    ci = pd.DataFrame({"model": cols, "rmse": point, "ci_2.5": lo, "ci_97.5": hi,
                       "n_rows": len(wide), "n_locations": len(groups)}).merge(per_model, left_on="model", right_index=True)
    ci.sort_values("rmse").to_csv(OUT / f"holdout_bootstrap_ci{suffix}.csv", index=False)
    print(ci.sort_values("rmse").round(3).to_string(index=False))

    for baseline, name in [("Persistence", "holdout_paired_bootstrap_vs_persistence"),
                           ("KalmanPersistence", "holdout_paired_bootstrap_vs_kalman_persistence")]:
        rng = np.random.default_rng(42)
        b = cols.index(baseline)
        diff = np.empty((5000, len(cols)))
        for i in range(len(diff)):
            r = np.sqrt(m[draw(rng)].mean(axis=0))
            # Paired: model and baseline RMSE are computed on the same resampled locations.
            diff[i] = r - r[b]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
        # Two-sided bootstrap p: twice the share of draws on the far side of zero.
        p = np.minimum(1.0, 2 * np.minimum((diff >= 0).mean(axis=0), (diff <= 0).mean(axis=0)))
        out = pd.DataFrame({"model": cols, "rmse": point, "baseline": baseline, "baseline_rmse": point[b],
                            "delta_rmse": point - point[b], "ci_lo": lo, "ci_hi": hi, "p_boot": p})
        out = out[out["model"] != baseline].copy()
        out["ci_excludes_0"] = (out["ci_lo"] > 0) | (out["ci_hi"] < 0)
        out["p_holm"] = holm(out["p_boot"].to_numpy())
        out["significant_holm"] = out["p_holm"] < 0.05
        out.sort_values("rmse").to_csv(OUT / f"{name}{suffix}.csv", index=False)
        print(f"\nvs {baseline}\n" + out.sort_values("rmse").round(3).to_string(index=False))


# Run the bootstrap on all holdout rows.
def main() -> None:
    df = load_predictions()
    run(df, "")


if __name__ == "__main__":
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    main()
