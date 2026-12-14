"""Hierarchical local-level state-space forecaster (paper Section 3.3, Tables 8-10).

Each location's index follows a local level observed with noise. The level starts from a
prior shrunk between its block mean and the district mean, and is updated with a Kalman
filter over the location's irregularly spaced observations. The trend is shared within a
block: the pooled within-location slope of all the block's locations (no per-location
slope, so a location with two or three points cannot produce an extreme slope).

Estimation (district and block means, block slopes) uses only observations before the
forecast origin. A forecast for month t filters every observation of that location dated
before t, so in the 2025 holdout the earlier 2025 observations are used as history, as
they are by every other model. Observation and level noise and the shrinkage weight are
fixed by configuration; three configurations are compared on the same rolling-origin
folds as the other forecasters, and the one with the lowest mean fold RMSE is reported
on the holdout. The holdout is never used to choose the configuration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.paper.forecasting.parameter_forecaster import (
    HOLDOUT_START,
    TARGET_COL,
    build_parameter_feature_dataset,
    load_parameter_monthly_data,
    rmse as calc_rmse,
    select_backtest_dates,
)

OUT_DIR = ROOT / "reproducibility_results" / "hierarchical_state_space"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Three fixed settings, not a tuned optimum: the one selected on rolling-origin sits at the edge
# of all three ranges, and a 180-setting grid (2026-12-03 scratch check) also picked an edge.
# `selected_at_grid_edge` in the summary records this.
CONFIGS = [
    ("obs=6, level=4, shrink=0.3", 6.0, 4.0, 0.3),
    ("obs=8, level=3, shrink=0.5", 8.0, 3.0, 0.5),
    ("obs=10, level=2, shrink=0.7", 10.0, 2.0, 0.7),
]


# Whole calendar months from earlier to later.
def months_between(later: pd.Timestamp, earlier: pd.Timestamp) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


# District mean, block means and pooled within-location block slopes, from data before the origin.
def estimate(obs: pd.DataFrame) -> dict:
    """District mean, block means and block trends from observations before the origin."""
    block_slopes = {}
    for block, b in obs.groupby("Block"):
        t = b.groupby("Location")["Date"].transform(lambda d: d.dt.year * 12 + d.dt.month).astype(float)
        # Centre time and WQI within each location, so the slope reflects within-location change only.
        t_c = t - t.groupby(b["Location"]).transform("mean")
        y_c = b[TARGET_COL] - b.groupby("Location")[TARGET_COL].transform("mean")
        denom = float((t_c ** 2).sum())
        block_slopes[block] = float((t_c * y_c).sum() / denom) if denom > 0 else 0.0
    return {
        "global_mean": float(obs[TARGET_COL].mean()),
        "block_means": obs.groupby("Block")[TARGET_COL].mean().astype(float).to_dict(),
        "block_slopes": block_slopes,
    }


# Kalman-style local-level filter over one location's earlier observations, then project to the target month.
def forecast(est: dict, history: pd.DataFrame, block: str, target: pd.Timestamp,
             obs_sigma: float, level_sigma: float, shrink: float) -> float:
    """Filter one location's observations dated before `target`, then project to `target`."""
    block_mean = est["block_means"].get(block, est["global_mean"])
    slope = est["block_slopes"].get(block, 0.0)
    # Start level is shrunk between the block mean and the district mean (partial pooling).
    level = shrink * block_mean + (1.0 - shrink) * est["global_mean"]
    var = obs_sigma ** 2
    prev = None
    for date, y in zip(history["Date"], history[TARGET_COL]):
        if prev is not None:
            dt = max(1, months_between(date, prev))
            level += slope * dt
            var += level_sigma ** 2 * dt
        # Standard Kalman update of the level with each observation.
        gain = var / (var + obs_sigma ** 2)
        level += gain * (float(y) - level)
        var *= 1.0 - gain
        prev = date
    if prev is None:
        return block_mean
    return level + slope * max(0, months_between(target, prev))


# Forecast every test row using only that location's observations dated before the row.
def predict(est: dict, obs: pd.DataFrame, test: pd.DataFrame, cfg: tuple) -> np.ndarray:
    by_loc = {k: g.sort_values("Date") for k, g in obs.groupby(["Block", "Location"])}
    empty = obs.iloc[:0]
    return np.array([
        forecast(est, (h := by_loc.get((r.Block, r.Location), empty))[h["Date"] < r.Date], r.Block, r.Date, *cfg)
        for r in test.itertuples(index=False)
    ])


# RMSE, MAE and R2.
def metrics(y_true, y_pred) -> dict[str, float]:
    return {"rmse": calc_rmse(y_true, y_pred), "mae": float(mean_absolute_error(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}


# Compare 3 fixed settings on rolling-origin folds, pick one by mean RMSE, then score it on the 2025 holdout.
def main() -> None:
    monthly = load_parameter_monthly_data()[["Block", "Location", "Date", "WQI_mean"]].rename(columns={"WQI_mean": TARGET_COL})
    # Evaluation rows are the same as for the other forecasters: every observed month that
    # has an earlier observation at the same location. Estimation and filtering use all
    # observations (including each location's first one).
    rows = build_parameter_feature_dataset(load_parameter_monthly_data())
    validation = rows[rows["Date"] < HOLDOUT_START]
    holdout = rows[rows["Date"] >= HOLDOUT_START]
    folds = select_backtest_dates(validation)

    cv_rows = []
    for label, obs, lvl, shrink in CONFIGS:
        for cutoff in folds:
            train = monthly[monthly["Date"] < cutoff]
            test = rows[rows["Date"] == cutoff]
            pred = predict(estimate(train), train, test, (obs, lvl, shrink))
            cv_rows.append({"config": label, "cutoff": cutoff.date().isoformat(), "n_train": len(train), "n_test": len(test),
                            **metrics(test[TARGET_COL], pred)})
    cv = pd.DataFrame(cv_rows)
    selection = (cv.groupby("config", sort=False)
                 .agg(mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"), mean_mae=("mae", "mean"), mean_r2=("r2", "mean"), folds=("rmse", "size"))
                 .reset_index())
    selected = selection.loc[selection["mean_rmse"].idxmin(), "config"]
    selection["selected"] = selection["config"] == selected

    holdout_rows = []
    selected_pred = None
    for label, obs, lvl, shrink in CONFIGS:
        pred = predict(estimate(monthly[monthly["Date"] < HOLDOUT_START]), monthly, holdout, (obs, lvl, shrink))
        holdout_rows.append({"config": label, "selected_on_rolling_origin": label == selected, "n_rows": len(holdout),
                             **metrics(holdout[TARGET_COL], pred)})
        if label == selected:
            selected_pred = pred
    holdout_metrics = pd.DataFrame(holdout_rows)

    detail = holdout[["Block", "Location", "Date", TARGET_COL]].rename(columns={TARGET_COL: "Actual_WQI"}).copy()
    detail["model"] = "Hierarchical"
    detail["Predicted_WQI"] = selected_pred
    detail["Absolute_Error"] = (detail["Actual_WQI"] - detail["Predicted_WQI"]).abs()

    cv.to_csv(OUT_DIR / "hierarchical_rolling_cv_metrics.csv", index=False)
    selection.to_csv(OUT_DIR / "hierarchical_config_selection.csv", index=False)
    holdout_metrics.to_csv(OUT_DIR / "hierarchical_holdout_metrics.csv", index=False)
    detail[["model", "Block", "Location", "Date", "Actual_WQI", "Predicted_WQI", "Absolute_Error"]].to_csv(
        OUT_DIR / "hierarchical_holdout_predictions.csv", index=False)
    sel = selection[selection["selected"]].iloc[0]
    hold = holdout_metrics[holdout_metrics["selected_on_rolling_origin"]].iloc[0]
    summary = {
        "selected_config": selected,
        "selection_rule": "lowest mean RMSE over the rolling-origin folds before the holdout, among three fixed settings",
        "selected_at_grid_edge": bool(all(
            v in (min(c[i] for c in CONFIGS), max(c[i] for c in CONFIGS))
            for i, v in zip((1, 2, 3), next(c for c in CONFIGS if c[0] == selected)[1:]))),
        "rolling_origin_folds": [d.date().isoformat() for d in folds],
        "rolling_origin_mean_rmse": round(float(sel["mean_rmse"]), 4),
        "rolling_origin_fold_rmse_min": round(float(cv[cv.config == selected].rmse.min()), 4),
        "rolling_origin_fold_rmse_max": round(float(cv[cv.config == selected].rmse.max()), 4),
        "holdout_rows": int(len(holdout)),
        "holdout_rmse": round(float(hold["rmse"]), 4),
        "holdout_mae": round(float(hold["mae"]), 4),
        "holdout_r2": round(float(hold["r2"]), 4),
    }
    (OUT_DIR / "hierarchical_summary.json").write_text(json.dumps(summary, indent=2))
    print(selection.to_string(index=False))
    print(holdout_metrics.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
