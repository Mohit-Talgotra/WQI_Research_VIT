"""Build the annual Salem-block dataset used by the LOGO, 2024-25 holdout and SHAP analyses.

Replaces the previous input, which was read from the hand-prepared workbook
'Salem Block - WQI Calculation Sheet Final.xlsx'. That workbook had the Nitrate and
Total Alkalinity values swapped for 13 of the 14 stations and computed the 2022-23
index from the swapped values without the sub-index cap.

Input : src/data/clean_records.csv (written by monthly.py; corrected dates, inconsistent
        records excluded, record-level WQI with the 300 sub-index cap)
Output: src/data/annual_salem_dataset.csv, one row per Salem-block gram panchayat and
        academic year (2022 = academic year 2022-23, 2023 = 2023-24, 2024 = 2024-25).
        Parameters are the mean over that year's records; WQI is the mean of the
        record-level WQI values (the same definition as the monthly panel).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RECORDS_PATH = ROOT / "src" / "data" / "clean_records.csv"
OUT_PATH = ROOT / "src" / "data" / "annual_salem_dataset.csv"

FEATURES = {
    "Chloride (as Cl) (mg/l)": "Cl",
    "Fluoride (as F) (mg/l)": "F",
    "Nitrate (as NO3) (mg/l)": "Nitrates",
    "Sulphate (as SO4) (mg/l)": "Sulphates",
    "TDS (mg/l)": "TDS",
    "Total Alkalinity (as Calcium Carbonate) (mg/l)": "Total Alkalinity",
    "Total Hardness (As CaCO3) (mg/l)": "Total Hardness",
    "pH (NA)": "pH",
}


def main() -> None:
    # Record-level data from monthly.py; only the Salem block has all three academic years.
    rec = pd.read_csv(RECORDS_PATH)
    salem = rec[rec["Block"] == "Salem"]
    # One row per station and academic year: mean of each parameter, mean record-level WQI, record count.
    annual = (
        salem.groupby(["Academic_year", "Location"])
        .agg(**{short: (col, "mean") for col, short in FEATURES.items()}, WQI=("WQI", "mean"), n_records=("WQI", "count"))
        .reset_index()
        .rename(columns={"Academic_year": "Year", "Location": "Place"})
    )
    # Label such as "2022-2023", kept for the figures.
    annual["Year_Str"] = annual["Year"].astype(str) + "-" + (annual["Year"] + 1).astype(str)
    annual = annual[["Year", "Place", *FEATURES.values(), "WQI", "Year_Str", "n_records"]]
    annual = annual.sort_values(["Year", "Place"]).reset_index(drop=True)
    # Save the annual dataset and print the yearly WQI summary.
    annual.to_csv(OUT_PATH, index=False)
    print(f"{len(annual)} rows, {annual.Place.nunique()} stations, years {sorted(annual.Year.unique())}")
    print(annual.groupby("Year").WQI.agg(["mean", "min", "max", "count"]).round(2).to_string())
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
