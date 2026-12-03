"""Table 6: rolling-origin validation summary over the pre-holdout folds, all forecasters."""
import pandas as pd
from _common import read, save

param = read("src/data/forecasting_parameters/model_comparison.csv", "src/paper/forecasting/parameter_forecaster.py")
gam = read("src/data/forecasting_gam/gam_model_comparison.csv", "src/paper/forecasting/gam_forecaster.py")
hier = read("reproducibility_results/hierarchical_state_space/hierarchical_config_selection.csv",
            "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py")
hier = hier[hier["selected"]].drop(columns=["selected"]).rename(columns={"config": "model"})
hier["model"] = "Hierarchical (" + hier["model"] + ")"
d = pd.concat([param, gam, hier], ignore_index=True).sort_values("mean_rmse")
save(d[["model", "mean_rmse", "std_rmse", "mean_mae", "mean_r2", "folds"]], "table_06_rolling_origin")
