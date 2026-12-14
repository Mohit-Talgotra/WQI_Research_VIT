from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from pymannkendall import original_test
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.structural import UnobservedComponents


PARAMETER_COLS = [
    "pH_mean",
    "TDS_mean",
    "Hardness_mean",
    "Chloride_mean",
    "Fluoride_mean",
    "Alkalinity_mean",
    "Sulphate_mean",
    "Nitrate_mean",
]

# True only for the F9 check (two_pass_smoother_check.py): gap months then take the two-pass
# smoothed level, which uses later observations. The paper pipeline keeps the causal filter.
USE_SMOOTHER = False


# Decimal year: year + (month - 1)/12.
def _decimal_year(dates: pd.Series) -> pd.Series:
    return dates.dt.year + (dates.dt.month - 1) / 12.0


# Theil-Sen (Sen's) slope: median of all pairwise slopes, in units per year.
def _median_pairwise_slope(years: np.ndarray, values: np.ndarray) -> float:
    slopes: list[float] = []
    for idx in range(len(values) - 1):
        year_deltas = years[idx + 1 :] - years[idx]
        # Pairs in the same month have no time difference and are skipped.
        valid = year_deltas != 0
        if np.any(valid):
            slopes.extend(((values[idx + 1 :][valid] - values[idx]) / year_deltas[valid]).tolist())
    return float(np.median(slopes)) if slopes else np.nan


# Sen's slope and MK trend per location from all rows given (only used for the deployment artifact).
def compute_sens_slopes(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Sen's slope features for each (Block, Location) time series.

    The slope columns are numeric units per year. Callers should pass only the
    training portion of the monthly data to avoid leaking holdout trends.
    """
    rows: list[dict[str, object]] = []
    for (block, location), group in monthly_df.groupby(["Block", "Location"], sort=False):
        group = group.sort_values("Date").reset_index(drop=True)
        decimal_year = _decimal_year(group["Date"])
        row: dict[str, object] = {"Block": block, "Location": location}
        for param in PARAMETER_COLS:
            series = pd.DataFrame(
                {"decimal_year": decimal_year, "value": group[param]}
            ).dropna(subset=["value"])
            if len(series) < 4:
                row[f"{param}_sens_slope"] = np.nan
                row[f"{param}_mk_trend"] = "unknown"
                continue
            try:
                row[f"{param}_sens_slope"] = _median_pairwise_slope(
                    series["decimal_year"].to_numpy(dtype=float),
                    series["value"].to_numpy(dtype=float),
                )
                row[f"{param}_mk_trend"] = original_test(series["value"].to_numpy()).trend
            except Exception:
                row[f"{param}_sens_slope"] = np.nan
                row[f"{param}_mk_trend"] = "unknown"
        rows.append(row)
    return pd.DataFrame(rows)


# Join per-location Sen's slopes onto a feature table.
def attach_sens_slopes(feature_df: pd.DataFrame, slopes_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join Sen's slope features onto a feature dataset."""
    return feature_df.merge(slopes_df, on=["Block", "Location"], how="left")


# Leakage-free slopes: each row uses only its location's observations before min(row date, origin).
def attach_causal_sens_slopes(feature_df: pd.DataFrame, monthly_df: pd.DataFrame, origin: pd.Timestamp | None) -> pd.DataFrame:
    """FIX 1: each row's slopes use only that location's observations dated before
    min(row Date, origin), so a training row's slope never contains its own target or later values."""
    cache: dict[tuple, dict[str, float]] = {}
    groups = {k: g.sort_values("Date") for k, g in monthly_df.groupby(["Block", "Location"], sort=False)}
    out = []
    for block, location, date in zip(feature_df["Block"], feature_df["Location"], feature_df["Date"]):
        # Decision: history is capped at the forecast origin, so slopes never see the target or the holdout.
        cutoff = date if origin is None else min(date, origin)
        key = (block, location, cutoff)
        if key not in cache:
            g = groups.get((block, location))
            g = g[g["Date"] < cutoff] if g is not None else monthly_df.iloc[:0]
            yrs = _decimal_year(g["Date"]).to_numpy(dtype=float)
            row = {}
            for param in PARAMETER_COLS:
                ok = g[param].notna().to_numpy()
                # Fewer than 4 earlier observations: slope left missing (CatBoost handles NaN).
                row[f"{param}_sens_slope"] = (
                    _median_pairwise_slope(yrs[ok], g[param].to_numpy(dtype=float)[ok]) if ok.sum() >= 4 else np.nan
                )
            cache[key] = row
        out.append(cache[key])
    return pd.concat([feature_df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# Names of the eight Sen's slope feature columns.
def get_sens_slope_feature_columns() -> list[str]:
    """Return the numeric Sen's slope columns used as model features."""
    return [f"{param}_sens_slope" for param in PARAMETER_COLS]



# Fill one parameter's gap months at one location with the causal (filtered) local-linear-trend Kalman level.
def kalman_fill_location(group: pd.DataFrame, param: str, fit_before: pd.Timestamp | None) -> pd.DataFrame:
    """
    Add a Kalman-filled value column for one parameter at one location.

    Observed values are passed through unchanged. Gap months receive the filtered level
    of a local-linear-trend model, which uses only observations up to that month.

    fit_before: the model's variance parameters are estimated from observations dated
    strictly before this timestamp (the forecast origin), so nothing after the origin
    influences the lag features or the Kalman persistence baseline. Pass None only for
    the final deployment model, where all data are legitimately available.

    If fewer than 3 observations are available for estimation, or estimation fails, the
    lag source falls back to carrying the last observation forward (also causal).
    """
    group = group.sort_values("Date").copy()
    series = group.set_index("Date")[param].asfreq("MS")
    observed_mask = ~series.isna()
    filled_col = f"{param}_kalman_filled"
    # Variance parameters are estimated only from data before the forecast origin.
    estimation = series if fit_before is None else series[series.index < fit_before]
    fallback = series.ffill()

    # Too little data to fit the model: carry the last observation forward (still causal).
    if estimation.notna().sum() < 3:
        group[filled_col] = group["Date"].map(fallback)
        return group

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            params = UnobservedComponents(estimation, level="local linear trend").fit(disp=False, maxiter=200).params
            # filter(), not smooth(): the filtered state at month t uses observations up to t only (no future leakage).
            # smooth() runs only when USE_SMOOTHER is set, for the F9 check.
            model = UnobservedComponents(series, level="local linear trend")
            result = model.smooth(params) if USE_SMOOTHER else model.filter(params)
        state = result.smoothed_state if USE_SMOOTHER else result.filtered_state
        filtered_level = pd.Series(state[0], index=series.index)
        filled_series = series.copy()
        # FIX 2: concentrations cannot be negative; the trend can carry the level below 0 in a gap.
        # Only gap months are filled; observed months keep their measured values. Clip at 0: concentrations cannot be negative.
        filled_series.loc[~observed_mask] = filtered_level.loc[~observed_mask].clip(lower=0.0)
        group[filled_col] = group["Date"].map(filled_series)
    # If the Kalman fit fails, fall back to last observation carried forward.
    except Exception:
        group[filled_col] = group["Date"].map(fallback)

    return group


# Build each location's full monthly spine (first to last observation) and Kalman-fill every parameter.
def kalman_fill_monthly_dataset(monthly_df: pd.DataFrame, fit_before: pd.Timestamp | None) -> pd.DataFrame:
    """
    Build complete monthly location spines and Kalman-fill parameter gaps.

    Returned rows include original observations plus synthetic gap months.
    The `is_observed` flag marks real rows; callers must use only those rows
    as prediction targets and use synthetic rows only for lag lookup.
    See kalman_fill_location for the meaning of fit_before.
    """
    groups: list[pd.DataFrame] = []
    for (block, location), group in monthly_df.groupby(["Block", "Location"], sort=False):
        group = group.sort_values("Date").reset_index(drop=True).copy()
        group["is_observed"] = True
        full_dates = pd.date_range(group["Date"].min(), group["Date"].max(), freq="MS")
        spine = pd.DataFrame({"Date": full_dates, "Block": block, "Location": location})
        merged = spine.merge(group, on=["Block", "Location", "Date"], how="left")
        # is_observed marks real rows; filled rows are used only as lag sources, never as targets.
        merged["is_observed"] = merged["is_observed"].fillna(False).astype(bool)

        for param in PARAMETER_COLS:
            merged = kalman_fill_location(merged, param, fit_before)

        groups.append(merged)

    if not groups:
        return pd.DataFrame(columns=["Block", "Location", "Date", "is_observed"])

    return (
        pd.concat(groups, ignore_index=True)
        .sort_values(["Block", "Location", "Date"])
        .reset_index(drop=True)
    )
