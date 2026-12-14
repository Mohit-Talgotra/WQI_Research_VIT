"""Build the record-level clean dataset and the monthly location panel.

Input : src/data/combined_water_quality_data.csv  (written by combine_water_quality.py,
        which reads every workbook below the raw-data folder, including nested folders)
Output: src/data/clean_records.csv                  one row per accepted laboratory record
        src/data/monthly_wqi_parameter_dataset.csv  one row per (Block, Location, month)
        src/data/qc/date_corrections.csv            every collection date that was corrected (CORRECT_DATES)
        src/data/qc/date_swap_candidates.csv        dates rules 1a-1c would change (not CORRECT_DATES)
        src/data/qc/excluded_records.csv            every record that was excluded, with the reason
        src/data/qc/panel_build_summary.csv         record counts at each step

Rules (all deterministic, no manual edits):
  1. (Applied only when CORRECT_DATES is True, as it is now.)
     Collection dates were typed as dd/mm/yyyy (or dd-mm-yyyy in one workbook). In some workbooks Excel converted the
     entries whose day was <= 12 into real dates using month-first order (so 08/06/2022,
     8 June, became 6 August). Those cells reach the CSV as 'YYYY-MM-DD HH:MM:SS', while
     entries Excel could not convert stay as 'dd/mm/yyyy' text.
       a. Workbook has both text and Excel-converted dates -> the Excel-converted ones are
          swapped back (month <-> day). Every such date has day <= 12, which is checked.
       b. Workbook has only Excel dates and all of them have day <= 12 (ambiguous) -> the
          reading (as stored or swapped) under which more records have a laboratory test
          date 0 to 60 days after collection is used for the whole workbook.
       c. Four Salem workbooks store dates as 1970-01-01 05:30:SS.fff: an Excel day number
          read as milliseconds since 1970 and shown in Indian time. When the milliseconds
          are present the day number is decoded (1899-12-30 + day number); the decoded date
          is used only if it lies in the folder's two calendar years. Otherwise the date
          stays missing.
       d. Otherwise the stored date is used.
       e. A date changed by rule a or b whose laboratory test date still does not lie 0 to 60
          days after it is left out of the monthly panel.
  2. A record is left out of the monthly panel if its date is missing or unparseable, or
     falls outside the two calendar years of its academic-year folder. Such records are
     kept in clean_records.csv (date_ok = False).
  3. A record is excluded everywhere if any of the eight WQI parameters is missing or
     non-numeric, or if it comes from Salem 2023-24 Dhalavaipatti, whose collection dates are
     all 1970 placeholders that cannot be decoded.
  4. A record is excluded everywhere if it is internally inconsistent: Fluoride above 20 mg/l (the
     audit's physical limit), Chloride below 5 mg/l, or Total Hardness below 10 mg/l. These
     values come from workbooks whose values sit in the wrong columns (for example
     Salem 2023-24 Ayyamperumampatti, where the Chloride column holds fluoride values and
     the Hardness column is 0). A record is also excluded everywhere if any parameter lies outside
     the physical plausibility range of audit.py (paper Table 3).
  5. WQI is computed per record (weighted arithmetic index, BIS IS 10500:2012 limits,
     sub-indices clipped to [0, 300]) and averaged per Block, Location (gram panchayat)
     and calendar month together with the eight parameters.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import PARAM_LIMITS  # noqa: E402  same plausibility ranges as the audit (paper Table 3)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "src" / "data"
COMBINED_PATH = DATA / "combined_water_quality_data.csv"
RECORDS_PATH = DATA / "clean_records.csv"
PANEL_PATH = DATA / "monthly_wqi_parameter_dataset.csv"
QC_DIR = DATA / "qc"

# True (decided 2026-12-12): rules 1a-1c below correct the collection dates, and every changed
# date is listed in qc/date_corrections.csv. False uses the dates as stored and lists the dates
# the rules would change in qc/date_swap_candidates.csv.
CORRECT_DATES = True
# Salem 2023-24 Dhalavaipatti stores every date as a 1970 placeholder without the day number.
EXCLUDED_WORKBOOKS = {"Salem/Salem 2023-2024/Dhalavaipatti.xlsx"}

# column in combined CSV -> (BIS limit S_n, ideal value V_ideal, panel column name)
STANDARDS = {
    "pH (NA)": (8.5, 7.0, "pH_mean"),
    "TDS (mg/l)": (500.0, 0.0, "TDS_mean"),
    "Total Hardness (As CaCO3) (mg/l)": (200.0, 0.0, "Hardness_mean"),
    "Chloride (as Cl) (mg/l)": (250.0, 0.0, "Chloride_mean"),
    "Fluoride (as F) (mg/l)": (1.0, 0.0, "Fluoride_mean"),
    "Total Alkalinity (as Calcium Carbonate) (mg/l)": (200.0, 0.0, "Alkalinity_mean"),
    "Sulphate (as SO4) (mg/l)": (200.0, 0.0, "Sulphate_mean"),
    "Nitrate (as NO3) (mg/l)": (45.0, 0.0, "Nitrate_mean"),
}
SUBINDEX_CAP = 300.0
K = 1.0 / sum(1.0 / sn for sn, _, _ in STANDARDS.values())
WEIGHTS = {col: K / sn for col, (sn, _, _) in STANDARDS.items()}
# A collection date is plausible if the lab test date is 0-60 days after it (used by rule 1b).
PLAUSIBLE_TEST_LAG_DAYS = (0, 60)


# Record-level WQI with BIS limits and the sub-index clipped to [0, 300].
def record_wqi(df: pd.DataFrame) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for col, (sn, vi, _) in STANDARDS.items():
        q = ((df[col] - vi) / (sn - vi) * 100.0).clip(lower=0.0, upper=SUBINDEX_CAP)
        total = total + q * WEIGHTS[col]
    return total


# Parse stored dates and label each as 'excel' (converted by Excel), 'text' (dd/mm/yyyy or dd-mm-yyyy) or 'other'.
def parse_dates(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (date, kind) where kind is 'excel', 'text' or 'other'."""
    raw = raw.astype("string").str.strip()
    is_excel = raw.str.fullmatch(r"\d{4}-\d{2}-\d{2} 00:00:00").fillna(False)
    is_slash = raw.str.fullmatch(r"\d{2}/\d{2}/\d{4}").fillna(False)
    # Ayodhiyapattanam 2024-25 Aachankuttapatti types dates as dd-mm-yyyy text.
    is_dash = raw.str.fullmatch(r"\d{2}-\d{2}-\d{4}").fillna(False)
    is_text = is_slash | is_dash
    date = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    date[is_excel] = pd.to_datetime(raw[is_excel].str[:10], format="%Y-%m-%d", errors="coerce")
    date[is_slash] = pd.to_datetime(raw[is_slash], format="%d/%m/%Y", errors="coerce")
    date[is_dash] = pd.to_datetime(raw[is_dash], format="%d-%m-%Y", errors="coerce")
    kind = pd.Series("other", index=raw.index)
    kind[is_excel] = "excel"
    kind[is_text] = "text"
    return date, kind


# Swap day and month of each date whose day is <= 12 (others cannot be swapped).
def swap_day_month(date: pd.Series) -> pd.Series:
    ok = date.notna() & (date.dt.day <= 12)
    out = pd.Series(pd.NaT, index=date.index, dtype="datetime64[ns]")
    out[ok] = pd.to_datetime(
        dict(year=date[ok].dt.year, month=date[ok].dt.day, day=date[ok].dt.month)
    )
    return out


EPOCH_IST = pd.Timestamp("1970-01-01 05:30:00")
EXCEL_DAY0 = pd.Timestamp("1899-12-30")


# Recover dates stored as 1970-01-01 05:30:SS.fff: the milliseconds are an Excel day number.
def decode_epoch_dates(raw: pd.Series) -> pd.Series:
    """'1970-01-01 05:30:44.920000' -> Excel day 44920 -> 2022-12-24 (needs the milliseconds)."""
    raw = raw.astype("string").str.strip()
    has_ms = raw.str.fullmatch(r"1970-01-01 05:30:\d{2}\.\d{3,6}").fillna(False)
    out = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    ms = (pd.to_datetime(raw[has_ms]) - EPOCH_IST).dt.total_seconds() * 1000.0
    out[has_ms] = EXCEL_DAY0 + pd.to_timedelta(ms.round(), unit="D")
    return out


# Apply date rules 1a-1c and log every change; returns the stored dates unless CORRECT_DATES is True,
# and a mask of swapped dates whose test date is still implausible (rule 1e).
def correct_collection_dates(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    collected, kind = parse_dates(df["Sample Collection date"])
    tested, tested_kind = parse_dates(df["Sample tested date"])
    tested_swapped = tested.where(~((tested_kind == "excel") & (tested.dt.day <= 12)), swap_day_month(tested))
    swapped = swap_day_month(collected)
    workbook = df["Source file"]

    excel = kind == "excel"
    has_text = (kind == "text").groupby(workbook).transform("any")
    has_excel = excel.groupby(workbook).transform("any")
    excel_day = collected.dt.day.where(excel)
    all_excel_le12 = excel_day.groupby(workbook).transform(lambda s: bool(s.dropna().le(12).all()) if s.notna().any() else False)

    # True where a lab test date lies 0-60 days after the given collection date (either test-date reading).
    def plausible(c: pd.Series) -> pd.Series:
        lo, hi = PLAUSIBLE_TEST_LAG_DAYS
        return (tested - c).dt.days.between(lo, hi) | (tested_swapped - c).dt.days.between(lo, hi)

    # Rule a: a workbook mixing text and Excel dates had its Excel dates converted month-first.
    rule_a = excel & has_text & has_excel & collected.dt.day.le(12)
    # Rule b: all-Excel workbook with every day <= 12, so use whichever reading fits the test dates better.
    ambiguous = excel & ~has_text & all_excel_le12
    score = (plausible(swapped).astype(int) - plausible(collected).astype(int)).where(ambiguous)
    rule_b = ambiguous & (score.groupby(workbook).transform("sum") > 0)

    use_swap = rule_a | rule_b
    corrected = collected.where(~use_swap, swapped)

    folder_year = df["Folder: Academic year"].str.extract(r"(\d{4})")[0].astype(float)
    decoded = decode_epoch_dates(df["Sample Collection date"])
    rule_c = decoded.notna() & decoded.dt.year.isin([2022, 2023, 2024, 2025]) & (
        (decoded.dt.year == folder_year) | (decoded.dt.year == folder_year + 1))
    corrected = corrected.where(~rule_c, decoded)

    # a swap leaves the date unchanged when day == month (e.g. 12/12); those are not logged
    changed = (use_swap | rule_c) & corrected.ne(collected)
    log = df.loc[changed, ["Source file", "S.No.", "Sample Id", "Sample Collection date", "Sample tested date"]].copy()
    log["date_as_stored"] = collected[changed].dt.date
    log["date_corrected"] = corrected[changed].dt.date
    log["rule"] = np.select(
        [rule_a[changed], rule_b[changed]],
        ["a: workbook mixes text and Excel dates", "b: ambiguous workbook, test-date lag"],
        "c: Excel day number stored as 1970 epoch time")
    # With CORRECT_DATES off, the log is still written (as date_swap_candidates.csv) for transparency.
    if not CORRECT_DATES:
        return collected, log, pd.Series(False, index=df.index)  # dates as stored; the log lists what rules a-c would change
    # Rule e: a swapped date that still does not sit 0-60 days before its test date.
    still_implausible = use_swap & tested.notna() & ~plausible(corrected)
    return corrected, log, still_implausible


# Build clean_records.csv and the monthly location panel, with QC logs and a step-by-step count summary.
def main() -> None:
    QC_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(COMBINED_PATH, dtype={"Sample Collection date": "string", "Sample tested date": "string"}, low_memory=False)
    steps = [("records in combined_water_quality_data.csv", len(df))]

    df["date"], date_log, still_implausible = correct_collection_dates(df)
    for stale in ("date_corrections.csv", "date_swap_candidates.csv"):
        (QC_DIR / stale).unlink(missing_ok=True)
    date_log.to_csv(QC_DIR / ("date_corrections.csv" if CORRECT_DATES else "date_swap_candidates.csv"), index=False)

    for col in STANDARDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    folder_year = df["Folder: Academic year"].str.extract(r"(\d{4})")[0].astype(float)

    value_reason = pd.Series("", index=df.index)
    date_reason = pd.Series("", index=df.index)

    # Record a reason for rows not already flagged, and add the count to the summary.
    def flag(target: pd.Series, mask: pd.Series, text: str) -> None:
        new = mask & (value_reason == "") & (target == "")
        target[new] = text
        steps.append((f"{'excluded' if target is value_reason else 'left out of monthly panel'}: {text}", int(new.sum())))

    flag(value_reason, df["Source file"].isin(EXCLUDED_WORKBOOKS), "workbook dates are undecodable 1970 placeholders (Salem 2023-24 Dhalavaipatti)")
    flag(value_reason, df[list(STANDARDS)].isna().any(axis=1), "a WQI parameter is missing or non-numeric")
    cl, hard, fl = (df["Chloride (as Cl) (mg/l)"], df["Total Hardness (As CaCO3) (mg/l)"], df["Fluoride (as F) (mg/l)"])
    # Internally inconsistent values come from shifted columns in some workbooks; drop the record.
    flag(value_reason, (fl > 20) | (cl < 5) | (hard < 10), "internally inconsistent values (likely shifted columns)")
    outside = pd.concat([(df[c] < lo) | (df[c] > hi) for c, (lo, hi) in PARAM_LIMITS.items()], axis=1).any(axis=1)
    flag(value_reason, outside, "value outside the physical plausibility range (paper Table 3)")
    stored = df["Sample Collection date"].fillna("")
    flag(date_reason, df["date"].isna() & ~stored.str.startswith("1970"), "collection date missing or unparseable")
    flag(date_reason, df["date"].isna() | (df["date"].dt.year < 2000), "placeholder date (before 2000, e.g. 1970-01-01)")
    flag(date_reason, still_implausible, "corrected collection date still not 0-60 days before the test date")
    # Dates must fall in the two calendar years of the academic-year folder.
    flag(date_reason, (df["date"].dt.year != folder_year) & (df["date"].dt.year != folder_year + 1), "date outside the folder's two calendar years")

    reason = value_reason.where(value_reason != "", date_reason)
    excluded = df[reason != ""].copy()
    excluded.insert(0, "used_in_annual_dataset", value_reason[reason != ""] == "")
    excluded.insert(0, "exclusion_reason", reason[reason != ""])
    excluded.drop(columns=["date"]).to_csv(QC_DIR / "excluded_records.csv", index=False)

    rec = df[value_reason == ""].copy()
    rec["date_ok"] = date_reason[value_reason == ""] == ""
    rec["Block"] = rec["Folder: Block"]
    # Location = gram panchayat (villages within it are averaged together).
    rec["Location"] = rec["Gram panchayat"].astype(str).str.strip()
    rec["Academic_year"] = folder_year[value_reason == ""].astype(int)
    rec["date"] = rec["date"].where(rec["date_ok"])
    rec["Year"] = rec["date"].dt.year
    rec["Month"] = rec["date"].dt.month
    rec["WQI"] = record_wqi(rec)
    rec["date_corrected"] = rec.index.isin(date_log.index) & rec["date_ok"] & CORRECT_DATES
    keep_cols = ["Block", "Location", "Village", "Academic_year", "date_ok", "date", "Year", "Month", "date_corrected",
                 "Source file", "Sample Id", *STANDARDS, "WQI"]
    rec[keep_cols].to_csv(RECORDS_PATH, index=False)
    steps.append(("records kept (all checks on values passed)", len(rec)))
    steps.append(("records kept with a usable date (monthly panel)", int(rec["date_ok"].sum())))
    steps.append(("panel records whose collection date was corrected", int(rec["date_corrected"].sum())))

    # Monthly panel: average record WQI and the eight parameters per Block, Location and calendar month.
    panel = (
        rec[rec["date_ok"]].groupby(["Block", "Location", "Year", "Month"])
        .agg(
            WQI_mean=("WQI", "mean"),
            WQI_std=("WQI", "std"),
            n_records=("WQI", "count"),
            n_unique_dates=("date", "nunique"),
            **{name: (col, "mean") for col, (_, _, name) in STANDARDS.items()},
        )
        .reset_index()
    )
    panel["Date"] = pd.to_datetime(dict(year=panel["Year"], month=panel["Month"], day=1))
    panel = panel.sort_values(["Block", "Location", "Date"]).reset_index(drop=True)
    panel.to_csv(PANEL_PATH, index=False)

    n_loc = panel.groupby(["Block", "Location"]).ngroups
    n_months = panel["Date"].nunique()
    # Every calendar month from the first to the last observed month, including months with no samples.
    n_span = len(pd.date_range(panel["Date"].min(), panel["Date"].max(), freq="MS"))
    steps += [
        ("panel rows (location-months)", len(panel)),
        ("locations (Block, gram panchayat pairs)", n_loc),
        ("distinct location names", panel["Location"].nunique()),
        ("distinct observed months", n_months),
        ("first month", panel["Date"].min().date().isoformat()),
        ("last month", panel["Date"].max().date().isoformat()),
        ("months in span (first to last month)", n_span),
        # Coverage denominator is locations x every month in the span (paper Section 2.2, Figure 4).
        ("coverage % of locations x months in span", round(100 * len(panel) / (n_loc * n_span), 2)),
    ]
    summary = pd.DataFrame(steps, columns=["step", "value"])
    summary.to_csv(QC_DIR / "panel_build_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {RECORDS_PATH}\nSaved {PANEL_PATH}\nQC logs in {QC_DIR}")


if __name__ == "__main__":
    main()
