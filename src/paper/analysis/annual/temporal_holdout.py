"""Annual temporal holdout (paper Table 7, Figure 15).

Train: academic years 2022-23 and 2023-24 (Year 2022, 2023); test: 2024-25 (Year 2024).
Input : src/data/annual_salem_dataset.csv (build_annual_dataset.py)
Output: reproducibility_results/table_07_temporal_holdout/temporal_holdout_comparison.csv
        reproducibility_results/table_07_temporal_holdout/temporal_holdout_predictions.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = ROOT / "src" / "data" / "annual_salem_dataset.csv"
OUT_DIR = ROOT / "reproducibility_results" / "table_07_temporal_holdout"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    # Train on 2022 and 2023, test on 2024; features are the eight parameters plus Year.
    features = [c for c in df.columns if c not in ("WQI", "Place", "Year_Str", "n_records")]
    train = df[df["Year"].isin([2022, 2023])]
    test = df[df["Year"] == 2024]
    print(f"train {len(train)} rows, test {len(test)} rows, features {features}")

    # Same model settings as the LOGO analysis, plus the training-mean baseline.
    models = {
        "GradientBoosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance")),
        "RandomForest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "LinearRegression": LinearRegression(),
        "MeanBaseline": DummyRegressor(strategy="mean"),
    }
    rows, preds = [], []
    for name, model in models.items():
        # Fit on the training years and score the 2024 predictions.
        model.fit(train[features], train["WQI"])
        p = model.predict(test[features])
        y = test["WQI"].to_numpy()
        rows.append({"model": name, "rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
                     "r2": float(r2_score(y, p)), "mean_residual": float(np.mean(y - p)),
                     "pred_min": float(p.min()), "pred_max": float(p.max()), "n_train": len(train), "n_test": len(test)})
        preds += [{"model": name, "Place": pl, "Year": 2024, "Actual_WQI": a, "Predicted_WQI": b, "Residual": a - b}
                  for pl, a, b in zip(test["Place"], y, p)]
    # Save the comparison and the per-station predictions, and print the year shift.
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "temporal_holdout_comparison.csv", index=False)
    pd.DataFrame(preds).to_csv(OUT_DIR / "temporal_holdout_predictions.csv", index=False)
    print(f"train mean WQI {train.WQI.mean():.2f}, test mean {test.WQI.mean():.2f}, test SD {test.WQI.std(ddof=0):.2f}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
