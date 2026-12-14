"""Table 10: location-block bootstrap 95% intervals for holdout RMSE, and paired RMSE
differences from naive persistence and from Kalman persistence (negative = better), with
Holm-adjusted p-values over the models compared with each baseline."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_10_bootstrap_intervals.csv"
SOURCES = [  # (result file, the script that writes it)
    (ROOT / "reproducibility_results/holdout_bootstrap_ci.csv",
     "src/paper/analysis/forecast_eval/paired_bootstrap.py"),
    (ROOT / "reproducibility_results/holdout_paired_bootstrap_vs_persistence.csv",
     "src/paper/analysis/forecast_eval/paired_bootstrap.py"),
    (ROOT / "reproducibility_results/holdout_paired_bootstrap_vs_kalman_persistence.csv",
     "src/paper/analysis/forecast_eval/paired_bootstrap.py"),
]

# Stop with the name of the script that makes a missing result file.
for path, made_by in SOURCES:
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")

table = pd.read_csv(SOURCES[0][0])[["model", "rmse", "ci_2.5", "ci_97.5", "n_rows", "n_locations"]]
for base, (path, _) in [("persistence", SOURCES[1]), ("kalman_persistence", SOURCES[2])]:
    paired = pd.read_csv(path)[["model", "delta_rmse", "ci_lo", "ci_hi", "ci_excludes_0", "p_holm", "significant_holm"]]
    paired = paired.rename(columns={c: f"{c}_vs_{base}" for c in paired.columns if c != "model"})
    table = table.merge(paired, on="model", how="left")
table = table.sort_values("rmse")

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
