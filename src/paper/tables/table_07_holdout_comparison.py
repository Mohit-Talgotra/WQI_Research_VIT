"""Table 7: forecasting comparison on the 2025 holdout, all forecasters."""
import pandas as pd
from _common import read, save

param = read("src/data/forecasting_parameters/holdout_comparison.csv", "src/paper/forecasting/parameter_forecaster.py")
gam = read("src/data/forecasting_gam/gam_holdout_comparison.csv", "src/paper/forecasting/gam_forecaster.py")
h = read("reproducibility_results/hierarchical_state_space/hierarchical_summary.json",
         "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py").iloc[0]
hier = pd.DataFrame([{"model": "Hierarchical", "rmse": h.holdout_rmse, "mae": h.holdout_mae, "r2": h.holdout_r2, "n_rows": h.holdout_rows}])
d = pd.concat([param, gam, hier], ignore_index=True).sort_values("rmse")
save(d[["model", "rmse", "mae", "r2", "n_rows"]], "table_07_holdout_comparison")
