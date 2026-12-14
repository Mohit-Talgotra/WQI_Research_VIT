"""Leave-one-location-out (LOGO) reconstruction of the annual WQI (paper Table 6, Figures 9-10).

Input : src/data/annual_salem_dataset.csv (build_annual_dataset.py)
Output: reproducibility_results/table_06_logo_cv/
          fold_details_<model>.csv      per held-out station RMSE / MAE / R2
          logo_predictions_<model>.csv  every held-out prediction
          logo_model_comparison.csv     mean and pooled metrics for all models

Features are the eight annual mean parameters plus Year. KNN_param is the same KNN
without Year. MeanBaseline predicts the training-fold mean.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = ROOT / "src" / "data" / "annual_salem_dataset.csv"
OUT_DIR = ROOT / "reproducibility_results" / "table_06_logo_cv"
NON_FEATURES = ["WQI", "Place", "Year_Str", "n_records"]

# The models compared, with whether each one gets Year as a feature.
def models() -> dict[str, tuple[object, bool]]:
    """name -> (estimator, uses Year)"""
    knn = lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance"))
    return {
        "KNN": (knn(), True),
        "KNN_param": (knn(), False),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42), True),
        "RandomForest": (RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1), True),
        "LinearRegression": (LinearRegression(), True),
        "Ridge": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), True),
        "MeanBaseline": (DummyRegressor(strategy="mean"), True),
    }


# Hold out each station in turn; return per-station metrics and every held-out prediction.
def run_logo(estimator, X: pd.DataFrame, y: pd.Series, groups: np.ndarray, years: pd.Series):
    folds, preds = [], []
    for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups)):
        # Fit on the other 13 stations, predict all years of the held-out one.
        estimator.fit(X.iloc[tr], y.iloc[tr])
        p = estimator.predict(X.iloc[te])
        yt = y.iloc[te]
        folds.append({"fold": fold, "test_group": groups[te[0]], "n_train": len(tr), "n_test": len(te),
                      "rmse": float(np.sqrt(mean_squared_error(yt, p))), "mae": float(mean_absolute_error(yt, p)),
                      "r2": float(r2_score(yt, p)) if len(te) >= 2 else np.nan})
        preds += [{"Place": groups[te[0]], "Year": int(yr), "actual": float(a), "predicted": float(b)}
                  for yr, a, b in zip(years.iloc[te], yt, p)]
    return pd.DataFrame(folds), pd.DataFrame(preds)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    # Features: the eight annual mean parameters plus Year; groups: the station name.
    X_all = df.drop(columns=NON_FEATURES)
    y = df["WQI"].astype(float)
    groups = df["Place"].to_numpy()
    print(f"{len(df)} location-years, {df.Place.nunique()} stations, features {list(X_all.columns)}")

    # Run LOGO for every model and save its per-station metrics and predictions.
    summary = []
    for name, (est, uses_year) in models().items():
        X = X_all if uses_year else X_all.drop(columns=["Year"])
        folds, preds = run_logo(est, X, y, groups, df["Year"])
        folds.to_csv(OUT_DIR / f"fold_details_{name}.csv", index=False)
        preds.to_csv(OUT_DIR / f"logo_predictions_{name}.csv", index=False)
        # Mean fold metrics average the stations; pooled metrics use all held-out location-years.
        summary.append({
            "model": name, "mean_rmse": folds.rmse.mean(), "std_rmse": folds.rmse.std(),
            "median_station_rmse": folds.rmse.median(),
            "mean_mae": folds.mae.mean(), "mean_r2": folds.r2.mean(),
            "pooled_rmse": float(np.sqrt(mean_squared_error(preds.actual, preds.predicted))),
            "pooled_mae": float(mean_absolute_error(preds.actual, preds.predicted)),
            "pooled_r2": float(r2_score(preds.actual, preds.predicted)),
            "n_folds": len(folds), "n_rows": len(preds),
        })
    # Save the comparison table and print it.
    out = pd.DataFrame(summary)
    out.to_csv(OUT_DIR / "logo_model_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
