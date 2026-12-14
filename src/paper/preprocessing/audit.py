"""Plausibility audit of the raw laboratory records (paper Table 3 ranges).

Reads src/data/combined_water_quality_data.csv (all workbooks, written by
combine_water_quality.py) and writes every value outside its physical plausibility
range to src/data/qc/out_of_range_values.csv. Values are only flagged here; the
exclusion rules themselves are applied in monthly.py.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
COMBINED_PATH = ROOT / "src" / "data" / "combined_water_quality_data.csv"
QC_DIR = ROOT / "src" / "data" / "qc"

# Physical plausibility limits; values outside are almost certainly entry errors.
# Physical plausibility ranges (paper Table 3); values outside are flagged, not removed.
PARAM_LIMITS = {
    "pH (NA)": (0, 14),
    "TDS (mg/l)": (0, 5000),
    "Total Hardness (As CaCO3) (mg/l)": (0, 2000),
    "Chloride (as Cl) (mg/l)": (0, 2000),
    "Fluoride (as F) (mg/l)": (0, 20),
    "Total Alkalinity (as Calcium Carbonate) (mg/l)": (0, 2000),
    "Sulphate (as SO4) (mg/l)": (0, 2000),
    "Nitrate (as NO3) (mg/l)": (0, 500),
}


# Write every out-of-range or non-numeric parameter value to qc/out_of_range_values.csv.
def main() -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(COMBINED_PATH, low_memory=False)
    rows = []
    for param, (lo, hi) in PARAM_LIMITS.items():
        values = pd.to_numeric(df[param], errors="coerce")
        bad = values.notna() & ((values < lo) | (values > hi))
        nonnumeric = values.isna() & df[param].notna()
        for mask, issue in [(bad, f"outside [{lo}, {hi}]"), (nonnumeric, "non-numeric")]:
            part = df.loc[mask, ["Source file", "S.No.", "Sample Id"]].copy()
            part["parameter"] = param
            part["value"] = df.loc[mask, param]
            part["issue"] = issue
            rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(QC_DIR / "out_of_range_values.csv", index=False)
    print(f"Records audited: {len(df):,}")
    print(out.groupby(["parameter", "issue"]).size().to_string() if len(out) else "No flagged values")
    print(f"Saved {QC_DIR / 'out_of_range_values.csv'}")


if __name__ == "__main__":
    main()
