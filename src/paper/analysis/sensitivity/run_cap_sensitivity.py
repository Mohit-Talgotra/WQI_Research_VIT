"""Sensitivity of the index to the sub-index cap (paper Section 4.4.6).

Recomputes the record-level WQI from src/data/clean_records.csv with the sub-index capped
at 200, at 300 (the paper's setting) and uncapped, then averages to location-months as in
monthly.py. Reports how often the cap binds, the index distribution, Fluoride's share of
the index and the number of location-months in each BIS class.
Output: reproducibility_results/cap_sensitivity_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RECORDS = ROOT / "src" / "data" / "clean_records.csv"
OUT = ROOT / "reproducibility_results" / "cap_sensitivity_summary.csv"

STANDARDS = {
    "pH (NA)": (8.5, 7.0),
    "TDS (mg/l)": (500.0, 0.0),
    "Total Hardness (As CaCO3) (mg/l)": (200.0, 0.0),
    "Chloride (as Cl) (mg/l)": (250.0, 0.0),
    "Fluoride (as F) (mg/l)": (1.0, 0.0),
    "Total Alkalinity (as Calcium Carbonate) (mg/l)": (200.0, 0.0),
    "Sulphate (as SO4) (mg/l)": (200.0, 0.0),
    "Nitrate (as NO3) (mg/l)": (45.0, 0.0),
}
K = 1.0 / sum(1.0 / sn for sn, _ in STANDARDS.values())


# Recompute WQI with the sub-index capped at 200, 300 and uncapped, and compare index, Fluoride share and classes.
def main() -> None:
    rec = pd.read_csv(RECORDS)
    rec = rec[rec["date_ok"]].copy()
    raw_q = pd.DataFrame({c: (rec[c] - vi) / (sn - vi) * 100.0 for c, (sn, vi) in STANDARDS.items()})
    rows = []
    for label, cap in [("Cap_200", 200.0), ("Cap_300 (paper)", 300.0), ("Uncapped", np.inf)]:
        q = raw_q.clip(lower=0.0, upper=cap)
        contrib = q * pd.Series({c: K / sn for c, (sn, _) in STANDARDS.items()})
        wqi = contrib.sum(axis=1)
        rec["WQI_cap"] = wqi
        panel = rec.groupby(["Block", "Location", "Year", "Month"])["WQI_cap"].mean()
        rows.append({
            "configuration": label,
            "records": len(rec),
            "records_where_cap_binds": int((raw_q > cap).any(axis=1).sum()),
            "record_wqi_mean": wqi.mean(), "record_wqi_median": wqi.median(), "record_wqi_max": wqi.max(),
            "mean_fluoride_share_pct": float((contrib["Fluoride (as F) (mg/l)"] / wqi).mean() * 100),
            "location_months": len(panel),
            "panel_wqi_mean": panel.mean(), "panel_wqi_max": panel.max(),
            "panel_good_lt100": int((panel < 100).sum()),
            "panel_poor_100_200": int(((panel >= 100) & (panel < 200)).sum()),
            "panel_very_poor_ge200": int((panel >= 200).sum()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
