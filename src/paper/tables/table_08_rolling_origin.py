"""Table 8: rolling-origin validation summary over the pre-holdout folds, all forecasters."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_08_rolling_origin.csv"
SOURCES = [  # (result file, the script that writes it)
    (ROOT / "src/data/forecasting_parameters/model_comparison.csv",
     "src/paper/forecasting/parameter_forecaster.py"),
    (ROOT / "src/data/forecasting_gam/gam_model_comparison.csv",
     "src/paper/forecasting/gam_forecaster.py"),
    (ROOT / "reproducibility_results/hierarchical_state_space/hierarchical_config_selection.csv",
     "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py"),
]

# Stop with the name of the script that makes a missing result file.
for path, made_by in SOURCES:
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")

param = pd.read_csv(SOURCES[0][0])  # parameter-first CatBoost, Direct CatBoost and the baselines
gam = pd.read_csv(SOURCES[1][0])
hier = pd.read_csv(SOURCES[2][0])  # every hierarchical configuration tried; keep the selected one
hier = hier[hier["selected"]].drop(columns=["selected"]).rename(columns={"config": "model"})
hier["model"] = "Hierarchical (" + hier["model"] + ")"
models = pd.concat([param, gam, hier], ignore_index=True).sort_values("mean_rmse")
table = models[["model", "mean_rmse", "std_rmse", "mean_mae", "mean_r2", "folds"]]

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
