"""Table 9: forecasting comparison on the 2025 holdout, all forecasters."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_09_holdout_comparison.csv"
SOURCES = [  # (result file, the script that writes it)
    (ROOT / "src/data/forecasting_parameters/holdout_comparison.csv",
     "src/paper/forecasting/parameter_forecaster.py"),
    (ROOT / "src/data/forecasting_gam/gam_holdout_comparison.csv",
     "src/paper/forecasting/gam_forecaster.py"),
    (ROOT / "reproducibility_results/hierarchical_state_space/hierarchical_summary.json",
     "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py"),
]

# Stop with the name of the script that makes a missing result file.
for path, made_by in SOURCES:
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")

param = pd.read_csv(SOURCES[0][0])  # parameter-first CatBoost, Direct CatBoost and the baselines
gam = pd.read_csv(SOURCES[1][0])
h = pd.read_json(SOURCES[2][0], typ="series")
hier = pd.DataFrame([{"model": "Hierarchical", "rmse": h.holdout_rmse, "mae": h.holdout_mae, "r2": h.holdout_r2, "n_rows": h.holdout_rows}])
models = pd.concat([param, gam, hier], ignore_index=True).sort_values("rmse")
table = models[["model", "rmse", "mae", "r2", "n_rows"]]

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
