"""LOGO table: leave-one-location-out reconstruction of the annual WQI on the 14 Salem-block
stations (paper Table 6). Mean fold RMSE averages the per-station RMSEs; pooled RMSE and R2 use
all 40 held-out location-years."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_06_logo_cv.csv"
SOURCES = [  # (result file, the script that writes it)
    (ROOT / "reproducibility_results/table_06_logo_cv/logo_model_comparison.csv",
     "src/paper/analysis/annual/logo_knn_gb.py"),
]

# Stop with the name of the script that makes a missing result file.
for path, made_by in SOURCES:
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")

s = pd.read_csv(SOURCES[0][0])
# The linear models recover the index formula exactly, so the paper reports them in the text, not the table.
table = s[s.model.isin(["KNN", "GradientBoosting", "RandomForest", "MeanBaseline"])]
table = table[["model", "mean_rmse", "median_station_rmse", "pooled_rmse", "pooled_r2", "n_rows"]].sort_values("pooled_rmse")

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
    print("\nReported in the text only:")
    print(s[s.model.isin(["LinearRegression", "Ridge", "KNN_param"])][["model", "mean_rmse", "pooled_rmse", "pooled_r2"]].to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
