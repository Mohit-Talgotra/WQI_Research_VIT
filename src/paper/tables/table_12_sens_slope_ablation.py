"""Table 12: Sen's slope feature ablation on the 2025 holdout (parameter-first CatBoost)."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_12_sens_slope_ablation.csv"
SOURCES = [  # (result file, the script that writes it)
    (ROOT / "reproducibility_results/ablation_sens_slope/ablation_sens_slope_comparison.csv",
     "src/paper/analysis/sensitivity/ablation_sens_slope.py"),
]

# Stop with the name of the script that makes a missing result file.
for path, made_by in SOURCES:
    if not path.exists():
        sys.exit(f"Missing {path.relative_to(ROOT)}. Run `python {made_by}` (or `python run_all.py`) first.")

table = pd.read_csv(SOURCES[0][0])

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
