"""SHAP attributions for the annual WQI reconstruction (paper Section 4.2.2, Figure 11).

A Random Forest (500 trees, min_samples_leaf=2, seed 42) is fitted to all location-years
of src/data/annual_salem_dataset.csv and explained in-sample with TreeExplainer. These
attributions describe the fitted model, not held-out (LOGO) predictions.
Stability: the per-row SHAP values are resampled with replacement 500 times (seed 42)
and the mean |SHAP| recomputed each time; the 2.5th and 97.5th percentiles are reported.
Outputs: reproducibility_results/shap_values.csv, reproducibility_results/shap_bootstrap_ci.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = ROOT / "src" / "data" / "annual_salem_dataset.csv"
OUT = ROOT / "reproducibility_results"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    # Same features as the LOGO models: eight annual mean parameters plus Year.
    X = df.drop(columns=["WQI", "Place", "Year_Str", "n_records"])
    y = df["WQI"].astype(float)
    # Fit the Random Forest on all location-years and explain it in-sample.
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X, y)
    values = shap.TreeExplainer(rf).shap_values(X)
    # Save the per-row SHAP values with the station, year and observed WQI.
    sv = pd.DataFrame(values, columns=X.columns)
    sv["Place"] = df["Place"]
    sv["Year"] = df["Year"]
    sv["WQI_actual"] = y
    sv.to_csv(OUT / "shap_values.csv", index=False)

    # Mean |SHAP| per feature, with a 500-draw bootstrap over rows for the 95% interval.
    vals = np.abs(values)
    rng = np.random.default_rng(42)
    boot = np.array([vals[rng.integers(0, len(vals), len(vals))].mean(axis=0) for _ in range(500)])
    ci = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": vals.mean(axis=0),
        "ci_2.5": np.percentile(boot, 2.5, axis=0),
        "ci_97.5": np.percentile(boot, 97.5, axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    ci.to_csv(OUT / "shap_bootstrap_ci.csv", index=False)
    print(ci.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
