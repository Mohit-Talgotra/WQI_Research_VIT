"""Table 3: parameters, BIS acceptable limits, ideal values, unit weights and plausibility ranges.

The values are the constants the pipeline itself uses (parameter_forecaster.py for the WQI
standards and weights, audit.py for the plausibility ranges), so the table cannot drift from the code.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.paper.forecasting.parameter_forecaster import PARAMETER_STANDARDS, WEIGHTS  # noqa: E402
from src.paper.preprocessing.audit import PARAM_LIMITS  # noqa: E402

OUT = ROOT / "reproducibility_results" / "paper_tables" / "table_03_parameters.csv"

rows = [{"Parameter": p.replace("_mean", ""), "BIS acceptable limit (Sn)": s["Sn"], "Ideal value": s["Videal"],
         "Unit weight (Wn)": WEIGHTS[p], "Plausibility range": f"{lo}-{hi}"}
        for (p, s), (lo, hi) in zip(PARAMETER_STANDARDS.items(), PARAM_LIMITS.values())]
table = pd.DataFrame(rows)

# Save the paper table to reproducibility_results/paper_tables/ and print it.
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT, index=False, float_format="%.4g")
with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
    print(table.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)}")
