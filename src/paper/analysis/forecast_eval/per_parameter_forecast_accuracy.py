"""Per-parameter 2025-holdout accuracy of the parameter-first CatBoost model (default
settings) against naive persistence, Kalman persistence and the location mean, in original
units and as RMSE divided by the holdout standard deviation (paper Section 4.4.4)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

R = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(R))
import src.paper.forecasting.parameter_forecaster as pf
from src.paper.forecasting.temporal_features import get_sens_slope_feature_columns

pm = pf.load_parameter_monthly_data()
ds = pf.build_origin_dataset(pm, pf.HOLDOUT_START)
fc = pf.get_parameter_feature_columns() + get_sens_slope_feature_columns()
tr = ds[ds.Date < pf.HOLDOUT_START]
te = ds[ds.Date >= pf.HOLDOUT_START]
#default parameter-first models, scored per parameter against persistence, Kalman persistence and the location mean.
pred, _ = pf.fit_predict_parameter_models(tr, te, fc, model_params=pf.DEFAULT_PARAMETER_MODEL_PARAMS)

rows = []
for p in pf.PARAMETER_COLS:
    y = te[f'{p}_target'].to_numpy()
    lm = tr.groupby(['Block', 'Location'])[f'{p}_target'].mean()
    loc = np.array([lm.get((r.Block, r.Location), tr[f'{p}_target'].mean()) for r in te.itertuples()])
    naive = te[f'{p}_last_obs'].to_numpy()
    kalman = te[f'{p}_lag_1'].to_numpy()
    f = lambda a: float(np.sqrt(np.mean((y - a) ** 2)))
    rows.append(dict(parameter=p, n=len(y), sd=float(y.std()),
                     rmse_model=f(pred[p].to_numpy()), rmse_persistence=f(naive), rmse_kalman_persistence=f(kalman), rmse_locmean=f(loc),
                     r2_model=r2_score(y, pred[p]), r2_persistence=r2_score(y, naive), r2_kalman_persistence=r2_score(y, kalman)))
o = pd.DataFrame(rows)
for c in ['model', 'persistence', 'kalman_persistence']:
    #rmse / holdout SD: above 1 means worse than a constant at the holdout mean.
    o[f'nrmse_{c}'] = o[f'rmse_{c}'] / o.sd
print(o.round(3).to_string(index=False))
o.round(4).to_csv(R / 'reproducibility_results/per_parameter_holdout_accuracy.csv', index=False)
