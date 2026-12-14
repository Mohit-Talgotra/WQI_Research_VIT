"""Self-check for the 2026-12-02 hierarchical-model and GAM fixes and the 2026-12-03 Sen's slope and Kalman fixes. Run: python src/paper/forecasting/check_forecast_fixes.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.paper.analysis.forecast_eval.run_hierarchical_forecasting import TARGET_COL, estimate, forecast  # noqa: E402
from src.paper.forecasting.gam_forecaster import build_gam, predict_gam  # noqa: E402

# Hierarchical: the block trend is the pooled within-location slope, and a location with
# two close, very different points can no longer produce an extreme forecast.
# Check 1: hierarchical block slope is the pooled within-location slope, and a spike cannot give an extreme forecast.
dates = pd.to_datetime(["2022-01-01", "2022-06-01", "2023-01-01"] * 2)
obs = pd.DataFrame({"Block": "B", "Location": ["a"] * 3 + ["b"] * 3, "Date": dates,
                    TARGET_COL: [60, 50, 36, 90, 80, 66]})  # both fall 2 points per month
est = estimate(obs)
assert abs(est["block_slopes"]["B"] + 2.0) < 1e-9
spike = pd.DataFrame({"Date": pd.to_datetime(["2023-01-01", "2023-02-01"]), TARGET_COL: [40.0, 100.0]})
f = forecast(est, spike, "B", pd.Timestamp("2024-06-01"), 10.0, 2.0, 0.7)
assert 0 < f < 100, f

# GAM: seen stations predict exactly as pygam does; an unseen station gets no station effect.
# Check 2: GAM predictions for seen stations match pygam; unseen stations get no station effect.
rng = np.random.default_rng(0)
n = 300
X = np.c_[rng.uniform(2022, 2025, n), rng.uniform(30, 90, n), rng.integers(1, 6, n),
          rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.integers(0, 5, n)]
y = 3 * (X[:, 0] - 2023) + 0.5 * X[:, 1] + 4 * X[:, 5] + rng.normal(0, 1, n)
gam = build_gam().fit(X, y)
seen = X[:5].copy()
assert np.allclose(predict_gam(gam, seen), gam.predict(seen))
unseen = seen.copy()
unseen[:, 5] = -1
no_station = gam.coef_[-1] + sum(gam.partial_dependence(term=i, X=seen) for i in range(5))
assert np.allclose(predict_gam(gam, unseen), no_station)
# Sen's slopes (2026-12-03): a row's slope uses only observations before it (and before the origin).
from src.paper.forecasting.temporal_features import (  # noqa: E402
    PARAMETER_COLS, attach_causal_sens_slopes, kalman_fill_monthly_dataset)
# Check 3: causal Sen's slopes ignore the row's own and later values, and respect the origin.
d = pd.date_range("2022-01-01", periods=8, freq="MS")
mon = pd.DataFrame({"Block": "B", "Location": "a", "Date": d})
for p in PARAMETER_COLS:
    mon[p] = [10.0, 12, 14, 16, 100, 100, 100, 100]  # 2/month for 4 points, then a jump
rows = mon[["Block", "Location", "Date"]].iloc[[3, 4, 7]]
out = attach_causal_sens_slopes(rows, mon, pd.Timestamp("2022-06-01"))
s = out["TDS_mean_sens_slope"].to_numpy()
assert np.isnan(s[0])  # only 3 earlier points
assert abs(s[1] - 24.0) < 1e-9  # 2 per month = 24 per year, the jump is not seen
assert abs(s[2] - 24.0) < 1e-6  # origin caps history at Jan-May: 6 of 10 pairwise slopes are 24
assert attach_causal_sens_slopes(rows, mon, None)["TDS_mean_sens_slope"].iloc[2] > 100  # uncapped sees the jump

# Kalman fill (2026-12-03): gap months are never negative.
# Check 4: Kalman-filled gap months are never negative.
mon2 = pd.DataFrame({"Block": "B", "Location": "a",
                     "Date": pd.to_datetime(["2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01", "2023-06-01"])})
for p in PARAMETER_COLS:
    mon2[p] = [40.0, 30, 20, 10, 50]  # steep fall, then a long gap
filled = kalman_fill_monthly_dataset(mon2, fit_before=None)
assert (filled[[f"{p}_kalman_filled" for p in PARAMETER_COLS]] >= 0).all().all()
print("check_forecast_fixes: all checks passed")
