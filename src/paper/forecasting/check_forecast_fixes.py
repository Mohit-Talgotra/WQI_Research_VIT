"""Self-check for the 2026-12-02 hierarchical-model and GAM fixes. Run: python src/paper/forecasting/check_forecast_fixes.py"""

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
dates = pd.to_datetime(["2022-01-01", "2022-06-01", "2023-01-01"] * 2)
obs = pd.DataFrame({"Block": "B", "Location": ["a"] * 3 + ["b"] * 3, "Date": dates,
                    TARGET_COL: [60, 50, 36, 90, 80, 66]})  # both fall 2 points per month
est = estimate(obs)
assert abs(est["block_slopes"]["B"] + 2.0) < 1e-9
spike = pd.DataFrame({"Date": pd.to_datetime(["2023-01-01", "2023-02-01"]), TARGET_COL: [40.0, 100.0]})
f = forecast(est, spike, "B", pd.Timestamp("2024-06-01"), 10.0, 2.0, 0.7)
assert 0 < f < 100, f

# GAM: seen stations predict exactly as pygam does; an unseen station gets no station effect.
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
print("check_forecast_fixes: all checks passed")
