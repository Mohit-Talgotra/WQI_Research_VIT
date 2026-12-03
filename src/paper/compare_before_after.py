"""Before/after table of every number reported in the paper.

BEFORE = the result files as they were before the 2026-12-02 corrections, kept unchanged in
         archive/before_2026-12-02/ (same relative paths as in the repository).
CORRECTED = the result files with the collection-date corrections applied (2026-12-02, before
         the decision to use dates as stored), kept in archive/with_date_corrections_2026-12-02/.
AFTER  = the result files written by the current code (run run_all.py first).

Every value is read from a result file; nothing is typed in. Where a quantity did not
exist before (or no longer exists), the cell says so. Output:
  reproducibility_results/BEFORE_AFTER.csv
  reproducibility_results/BEFORE_AFTER.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / "archive" / "before_2026-12-02"
CORRECTED = ROOT / "archive" / "with_date_corrections_2026-12-02"
AFTER = ROOT
NA = "not computed"
ROWS: list[dict] = []
SECTION = ""


def section(name: str) -> None:
    global SECTION
    SECTION = name


def fmt(v) -> str:
    if v is None:
        return NA
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    v = float(v)
    if np.isnan(v):
        return NA
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        return f"{v:.3g}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"


def add(quantity: str, getter, source: str) -> None:
    vals = []
    for root in (BEFORE, CORRECTED, AFTER):
        try:
            vals.append(getter(root))
        except (FileNotFoundError, KeyError, IndexError, ValueError):
            vals.append(None)
    ROWS.append({"section": SECTION, "quantity": quantity, "before": fmt(vals[0]), "with_date_corrections": fmt(vals[1]), "after": fmt(vals[2]), "source": source})


def csv(root: Path, rel: str, **kw) -> pd.DataFrame:
    return pd.read_csv(root / rel, **kw)


def row(df: pd.DataFrame, col: str, val) -> pd.Series:
    r = df[df[col] == val]
    if r.empty:
        raise KeyError(val)
    return r.iloc[0]


# ---------------------------------------------------------------------------
PANEL = "src/data/monthly_wqi_parameter_dataset.csv"
COMBINED = "src/data/combined_water_quality_data.csv"


def panel(root):
    return csv(root, PANEL, parse_dates=["Date"])


def wqi_class_counts(root, lo, hi):
    w = panel(root).WQI_mean
    return int(((w >= lo) & (w < hi)).sum())


def fluoride_share(root):
    d = panel(root)
    std = {"pH_mean": (8.5, 7), "TDS_mean": (500, 0), "Hardness_mean": (200, 0), "Chloride_mean": (250, 0),
           "Fluoride_mean": (1, 0), "Alkalinity_mean": (200, 0), "Sulphate_mean": (200, 0), "Nitrate_mean": (45, 0)}
    k = 1 / sum(1 / s for s, _ in std.values())
    q = {c: np.clip(100 * (d[c] - v) / (s - v), 0, 300) * k / s for c, (s, v) in std.items()}
    return float((q["Fluoride_mean"] / sum(q.values())).mean() * 100)


section("Data and monthly panel (Sections 2.2-2.4, Figure 5)")
add("Raw records ingested (combined CSV)", lambda r: len(csv(r, COMBINED, low_memory=False)), COMBINED)
add("Records in the monthly panel (sum of n_records)", lambda r: int(panel(r).n_records.sum()), PANEL)
add("Location-months (panel rows)", lambda r: len(panel(r)), PANEL)
add("Locations (Block, Location pairs)", lambda r: panel(r).groupby(["Block", "Location"]).ngroups, PANEL)
add("Distinct location names", lambda r: panel(r).Location.nunique(), PANEL)
add("Distinct observed months", lambda r: panel(r).Date.nunique(), PANEL)
add("First observed month", lambda r: str(panel(r).Date.min().date()), PANEL)
add("Last observed month", lambda r: str(panel(r).Date.max().date()), PANEL)
add("Coverage, % of locations x observed months",
    lambda r: 100 * len(panel(r)) / (panel(r).groupby(["Block", "Location"]).ngroups * panel(r).Date.nunique()), PANEL)
add("Median observed months per location", lambda r: float(panel(r).groupby(["Block", "Location"]).size().median()), PANEL)
for b in ["Ayodhiyapattanam", "Panamarathupatti", "Salem", "Veerapandi", "Yercaud"]:
    add(f"Panel rows, {b}", lambda r, b=b: int((panel(r).Block == b).sum()), PANEL)
add("Panel rows in 2025", lambda r: int((panel(r).Date.dt.year == 2025).sum()), PANEL)
add("Collection dates corrected (day/month swap or 1970 decoding)",
    lambda r: len(csv(r, "src/data/qc/date_corrections.csv")) if (r / "src/data/qc/date_corrections.csv").exists() else 0,
    "src/data/qc/date_corrections.csv")
add("Collection dates the correction rules would change (not applied)",
    lambda r: len(csv(r, "src/data/qc/date_swap_candidates.csv")), "src/data/qc/date_swap_candidates.csv")
add("Records excluded as internally inconsistent (shifted columns)",
    lambda r: int(csv(r, "src/data/qc/excluded_records.csv", low_memory=False).exclusion_reason.str.startswith("internally").sum()),
    "src/data/qc/excluded_records.csv")

section("Index distribution (Sections 2.3-2.5, Figures 2-3)")
add("Mean location-month WQI", lambda r: panel(r).WQI_mean.mean(), PANEL)
add("Median location-month WQI", lambda r: panel(r).WQI_mean.median(), PANEL)
add("SD of location-month WQI", lambda r: panel(r).WQI_mean.std(), PANEL)
add("Maximum location-month WQI", lambda r: panel(r).WQI_mean.max(), PANEL)
add("Location-months Good (< 100)", lambda r: wqi_class_counts(r, -np.inf, 100), PANEL)
add("Location-months Poor (100-200)", lambda r: wqi_class_counts(r, 100, 200), PANEL)
add("Location-months Very Poor (>= 200)", lambda r: wqi_class_counts(r, 200, np.inf), PANEL)
add("Mean Fluoride share of the index (%)", fluoride_share, PANEL)
for p in ["TDS_mean", "Hardness_mean", "Chloride_mean", "Fluoride_mean", "Sulphate_mean", "Nitrate_mean"]:
    add(f"Pearson r, WQI vs {p}", lambda r, p=p: panel(r)[["WQI_mean", p]].corr().iloc[0, 1], PANEL)

section("Autocorrelation (Section 2.7, Figure 4)")
ACF = "figures/paper_v2/F05_acf_values.csv"
for g in ["Salem", "Ayodhiyapattanam", "Panamarathupatti", "Veerapandi", "Yercaud", "All five blocks"]:
    add(f"Lag-1 ACF of block-mean WQI, {g}", lambda r, g=g: row(csv(r, ACF).query("lag == 1"), "group", g).acf, ACF)
    add(f"Observed months in block-mean series, {g}", lambda r, g=g: int(row(csv(r, ACF).query("lag == 1"), "group", g).n_obs_months), ACF)

section("Trend tests, original panel (Table 4, Section 4.1)")
TR = "src/data/analysis/trend_summary_global.csv"
for p in ["pH_mean", "TDS_mean", "Hardness_mean", "Chloride_mean", "Fluoride_mean", "Alkalinity_mean", "Sulphate_mean", "Nitrate_mean", "WQI_mean"]:
    for ds in ["Original", "Linear_Interpolated", "Spline_Interpolated"]:
        add(f"Mann-Kendall p, {p}, {ds}",
            lambda r, p=p, ds=ds: row(csv(r, TR).query("Dataset == @ds"), "Parameter", p).p_value, TR)
    add(f"Mann-Kendall trend, {p}, Original", lambda r, p=p: row(csv(r, TR).query("Dataset == 'Original'"), "Parameter", p).Trend, TR)
    add(f"Mann-Kendall Z, {p}, Original", lambda r, p=p: row(csv(r, TR).query("Dataset == 'Original'"), "Parameter", p).z_stat, TR)
add("Months in original district series", lambda r: int(row(csv(r, TR).query("Dataset == 'Original'"), "Parameter", "WQI_mean").n_obs), TR)
TL = "src/data/analysis/trend_summary_per_location.csv"
for ds in ["Original", "Linear_Interpolated", "Spline_Interpolated"]:
    for t in ["decreasing", "increasing", "no trend"]:
        add(f"Locations with WQI trend '{t}', {ds}",
            lambda r, ds=ds, t=t: int(((csv(r, TL).Parameter == "WQI_mean") & (csv(r, TL).Dataset == ds) & (csv(r, TL).Trend == t)).sum()), TL)

section("Mixed-effects slopes (Table 5)")
ME = "src/data/analysis/mixed_effects_temporal_summary.csv"
for p in ["WQI_mean", "Fluoride_mean", "TDS_mean", "Hardness_mean", "Nitrate_mean"]:
    add(f"Slope per year, {p}", lambda r, p=p: row(csv(r, ME), "Parameter", p).Decimal_Year_slope, ME)
    add(f"Converged, {p}", lambda r, p=p: bool(row(csv(r, ME), "Parameter", p).Converged), ME)

section("Balanced-panel check (Section 4.1)")
BP = "reproducibility_results/balanced_panel_trend.csv"
for p in ["TDS_mean", "Fluoride_mean", "WQI_mean"]:
    add(f"Balanced panel stations, {p}", lambda r, p=p: int(csv(r, BP).query("param == @p and panel == 'balanced'").n_stations.iloc[0]), BP)
    add(f"Within-station slope per year, {p}", lambda r, p=p: csv(r, BP).query("param == @p and panel == 'balanced'").fe_slope_per_year.iloc[0], BP)
    add(f"Within-station slope p, {p}", lambda r, p=p: csv(r, BP).query("param == @p and panel == 'balanced'").fe_p.iloc[0], BP)

section("Gap-filling masking test (Section 2.8)")
MK = "reproducibility_results/imputation_masking_summary.csv"
for p in ["pH_mean", "TDS_mean", "Fluoride_mean", "Sulphate_mean"]:
    for m in ["linear", "spline", "kalman", "mean"]:
        add(f"Normalised RMSE, {p}, {m}", lambda r, p=p, m=m: row(csv(r, MK), "param", p)[f"nrmse_{m}"], MK)
add("Masked values per parameter", lambda r: int(csv(r, MK).n.iloc[0]), MK)

section("Annual dataset, LOGO reconstruction (Table 6, Figures 10-12)")
ANN_B = "src/results/rf_results/final_df_for_analysis.csv"
ANN_A = "src/data/annual_salem_dataset.csv"
add("Annual location-years", lambda r: len(csv(r, ANN_A if r != BEFORE else ANN_B)), f"{ANN_B} -> {ANN_A}")
for y in [2022, 2023, 2024]:
    add(f"Mean annual WQI, Salem block, {y}", lambda r, y=y: csv(r, ANN_A if r != BEFORE else ANN_B).query("Year == @y").WQI.mean(), f"{ANN_B} -> {ANN_A}")
add("Maximum annual WQI", lambda r: csv(r, ANN_A if r != BEFORE else ANN_B).WQI.max(), f"{ANN_B} -> {ANN_A}")
LOGO_B = "src/results/rf_results/logo_model_comparison.csv"
LOGO_A = "reproducibility_results/table3_logo_cv/logo_model_comparison.csv"
LOGO_HAND = "reproducibility_results/table3_logo_cv/logo_model_comparison_complete.csv"


def logo(r, model, col):
    if r != BEFORE:
        return row(csv(r, LOGO_A), "model", model)[col]
    if model == "MeanBaseline":  # before: only in the hand-typed file
        return row(csv(r, LOGO_HAND), "model", "Mean Baseline")[col]
    if model == "KNN_param":  # before: computed inside the figure script from the per-fold file
        return csv(r, "figures/paper_v2/F13_logo_values.csv").set_index("key").loc["KNN_param", col]
    return row(csv(r, LOGO_B), "model", model)[col]


for m in ["KNN", "KNN_param", "GradientBoosting", "RandomForest", "LinearRegression", "MeanBaseline"]:
    for c in ["mean_rmse", "pooled_rmse", "pooled_r2"]:
        add(f"LOGO {c}, {m}", lambda r, m=m, c=c: logo(r, m, c), f"{LOGO_B} (+ hand-typed mean baseline) -> {LOGO_A}")
SH = "reproducibility_results/shap_bootstrap_ci.csv"
for f, name in [("F", "Fluoride"), ("Year", "Year"), ("Total Hardness", "Total Hardness"), ("TDS", "TDS"), ("pH", "pH")]:
    add(f"Mean |SHAP|, {name}", lambda r, f=f: row(csv(r, SH), "feature", f).mean_abs_shap, SH)
    add(f"SHAP 95% interval, {name}", lambda r, f=f: f"{row(csv(r, SH), 'feature', f)['ci_2.5']:.2f} to {row(csv(r, SH), 'feature', f)['ci_97.5']:.2f}", SH)

section("Annual temporal holdout, 2024-25 (Table 9, Figure 16)")
TH = "reproducibility_results/table4_temporal_holdout/temporal_holdout_comparison.csv"
TH_DEP = "reproducibility_results/table4_temporal_holdout/temporal_holdout_comparison_complete_deprecated.csv"


def th(r, model, col):
    if r == BEFORE and model == "MeanBaseline":
        return row(csv(r, TH_DEP), "model", "Mean Baseline")[col]
    return row(csv(r, TH), "model", model)[col]


for m in ["GradientBoosting", "KNN", "RandomForest", "LinearRegression", "MeanBaseline"]:
    for c in ["rmse", "mae", "r2"]:
        add(f"2024-25 holdout {c}, {m}", lambda r, m=m, c=c: th(r, m, c), TH)

section("Hazard classification (Tables 7-8)")
CB = "reproducibility_results/table3_bis_classification_corrected/logo_classification_binary.csv"
C3 = "reproducibility_results/table3_bis_classification_corrected/logo_classification_3class.csv"
for m in ["Majority Baseline", "Random Forest (Balanced)", "Gradient Boosting (Balanced)", "Logistic Regression (Balanced)"]:
    add(f"Binary accuracy %, {m}", lambda r, m=m: row(csv(r, CB), "Model", m)["Accuracy (%)"], CB)
    add(f"Binary recall Not-Good, {m}", lambda r, m=m: row(csv(r, CB), "Model", m)["Recall (Not-Good)"], CB)
    add(f"Binary recall Not-Good 95% interval, {m}",
        lambda r, m=m: f"{row(csv(r, CB), 'Model', m)['Recall_CI_2.5 (Not-Good)']:.2f} to {row(csv(r, CB), 'Model', m)['Recall_CI_97.5 (Not-Good)']:.2f}", CB)
    add(f"3-class macro F1, {m}", lambda r, m=m: row(csv(r, C3), "Model", m)["Macro F1"], C3)
CJ = "reproducibility_results/table3_bis_classification_corrected/logo_classification_summary.json"
add("Not-Good location-months", lambda r: json.loads((r / CJ).read_text())["Binary"]["Class_Distribution"]["Not-Good"], CJ)
add("LOGO folds (locations)", lambda r: json.loads((r / CJ).read_text())["Binary"]["Num_Locations"], CJ)

section("Forecasting, rolling origin (Table 10)")
MC = "src/data/forecasting_parameters/model_comparison.csv"
GM = "src/data/forecasting_gam/gam_model_comparison.csv"


def rolling(r, model, col):
    # Before, "Persistence" was the Kalman-filter value; it is compared with KalmanPersistence.
    if r == BEFORE and model == "KalmanPersistence":
        model = "Persistence"
    elif r == BEFORE and model == "Persistence":
        raise KeyError(model)
    src = GM if model == "GAM" else MC
    return row(csv(r, src), "model", model)[col]


for m in ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost", "GAM", "SeasonalMean", "LocationMean"]:
    for c in ["mean_rmse", "std_rmse", "mean_r2"]:
        add(f"Rolling-origin {c}, {m}", lambda r, m=m, c=c: rolling(r, m, c), f"{MC}, {GM}")
TU = "src/data/forecasting_parameters/tuning_results.csv"
add("Selected CatBoost configuration", lambda r: row(csv(r, TU), "selected", True).candidate_name, TU)
add("Selected configuration, tuning mean RMSE", lambda r: row(csv(r, TU), "selected", True).mean_rmse, TU)
META = "src/data/forecasting_parameters/model_meta.json"
add("Rolling-origin dates", lambda r: f"{json.loads((r / META).read_text())['validation_dates'][0]} to {json.loads((r / META).read_text())['validation_dates'][-1]}", META)

section("Forecasting, 2025 holdout (Tables 11-13, Figures 17-22)")
HC = "src/data/forecasting_parameters/holdout_comparison.csv"
GH = "src/data/forecasting_gam/gam_holdout_comparison.csv"
HS = "reproducibility_results/hierarchical_state_space/hierarchical_summary.json"


def holdout(r, model, col):
    if model == "Hierarchical":
        j = json.loads((r / HS).read_text())
        key = {"rmse": ("Best_Hierarchical_RMSE", "holdout_rmse"), "r2": ("Best_Hierarchical_R2", "holdout_r2"), "mae": (None, "holdout_mae")}[col]
        k = key[0] if r == BEFORE else key[1]
        if k is None:
            raise KeyError(col)
        return j[k]
    if r == BEFORE and model == "KalmanPersistence":
        model = "Persistence"
    elif r == BEFORE and model == "Persistence":
        raise KeyError(model)
    src = GH if model == "GAM" else HC
    return row(csv(r, src), "model", model)[col]


add("Holdout rows", lambda r: int(row(csv(r, HC), "model", "DirectCatBoost").n_rows), HC)
PFD = "src/data/forecasting_parameters/parameter_feature_dataset.csv"
add("Holdout locations", lambda r: csv(r, PFD).query("Date >= '2025-01-01'").groupby(["Block", "Location"]).ngroups, PFD)
add("Training rows before the holdout", lambda r: json.loads((r / META).read_text())["training_rows_before_holdout"] if r != BEFORE else int(csv(r, "src/data/forecasting_parameters/parameter_feature_dataset.csv").query("Date < '2025-01-01'").shape[0]), META)
for m in ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost", "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]:
    for c in ["rmse", "mae", "r2"]:
        add(f"Holdout {c}, {m}", lambda r, m=m, c=c: holdout(r, m, c), f"{HC}, {GH}, {HS}")
HJ = "reproducibility_results/hierarchical_state_space/hierarchical_summary.json"
add("Hierarchical configuration reported", lambda r: json.loads((r / HJ).read_text()).get("selected_config") or json.loads((r / HJ).read_text())["Best_Hierarchical_Model"], HJ)
CI = "reproducibility_results/holdout_bootstrap_ci.csv"


def boot_ci(r, model):
    d = csv(r, CI)
    if r == BEFORE and model == "KalmanPersistence":
        model = "Persistence"
    elif r == BEFORE and model == "Persistence":
        raise KeyError(model)
    x = row(d, "model", model)
    return f"{x['ci_2.5']:.2f} to {x['ci_97.5']:.2f}"


for m in ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost", "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]:
    add(f"Holdout RMSE 95% interval, {m}", lambda r, m=m: boot_ci(r, m), CI)
PB_K = ("reproducibility_results/holdout_paired_bootstrap_vs_persistence.csv", "reproducibility_results/holdout_paired_bootstrap_vs_kalman_persistence.csv")
PB_N = "reproducibility_results/holdout_paired_bootstrap_vs_persistence.csv"


def paired(r, model, baseline):
    if baseline == "KalmanPersistence":
        d = csv(r, PB_K[0] if r == BEFORE else PB_K[1])
        x = row(d, "model", model)
        delta = x["delta_vs_persistence"] if r == BEFORE else x["delta_rmse"]
    else:
        if r == BEFORE:
            raise KeyError(baseline)
        x = row(csv(r, PB_N), "model", model)
        delta = x["delta_rmse"]
    return f"{delta:+.2f} [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}]"


for base, label in [("KalmanPersistence", "Kalman persistence"), ("Persistence", "naive persistence")]:
    for m in ["ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost", "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]:
        add(f"RMSE difference vs {label} [95% interval], {m}", lambda r, m=m, b=base: paired(r, m, b), "reproducibility_results/holdout_paired_bootstrap_*.csv")
GP = "src/data/forecasting_parameters/persistence_by_gap_length.csv"
for b in ["1mo", "2mo", "3mo", "4-6mo", "7mo+"]:
    add(f"Gap bucket {b}: rows", lambda r, b=b: int(row(csv(r, GP), "bucket", b)["count"]), GP)
    add(f"Gap bucket {b}: Kalman persistence MAE",
        lambda r, b=b: row(csv(r, GP), "bucket", b)["mean" if r == BEFORE else "kalman_persistence_mae"], GP)
    add(f"Gap bucket {b}: naive persistence MAE",
        lambda r, b=b: row(csv(r, GP), "bucket", b)["persistence_mae"], GP)

section("Per-parameter accuracy and ablation (Sections 4.4.4-4.4.5, Table 14)")
PP = "reproducibility_results/per_parameter_holdout_accuracy.csv"
for p in ["pH_mean", "TDS_mean", "Hardness_mean", "Chloride_mean", "Fluoride_mean", "Alkalinity_mean", "Sulphate_mean", "Nitrate_mean"]:
    add(f"RMSE / SD, model, {p}", lambda r, p=p: row(csv(r, PP), "parameter", p).nrmse_model, PP)
    add(f"RMSE / SD, Kalman persistence, {p}",
        lambda r, p=p: row(csv(r, PP), "parameter", p)["nrmse_persistence" if r == BEFORE else "nrmse_kalman_persistence"], PP)
    add(f"RMSE / SD, naive persistence, {p}",
        lambda r, p=p: (_ for _ in ()).throw(KeyError(p)) if r == BEFORE else row(csv(r, PP), "parameter", p).nrmse_persistence, PP)
AB = "reproducibility_results/ablation_sens_slope/ablation_sens_slope_comparison.csv"
for m in ["ParameterCatBoost Default (WITH Slope)", "ParameterCatBoost Default (WITHOUT Slope)",
          "ParameterCatBoost Tuned (WITH Slope)", "ParameterCatBoost Tuned (WITHOUT Slope)"]:
    add(f"Ablation RMSE, {m}", lambda r, m=m: row(csv(r, AB), "Model", m).RMSE, AB)
HD = "reproducibility_results/heldout_station_forecast.csv"
for m in ["TrainMean", "MeanOthers", "IDW_recent", "Ridge", "GB", "RF"]:
    add(f"Held-out-station RMSE, {m}", lambda r, m=m: row(csv(r, HD), "model", m).rmse, HD)

section("Sub-index cap sensitivity (Section 4.4.6)")
CP = "reproducibility_results/cap_sensitivity_summary.csv"


def cap(r, label_before, label_after, col_before, col_after):
    if r == BEFORE:
        return row(csv(r, CP), "Configuration", label_before)[col_before]
    return row(csv(r, CP), "configuration", label_after)[col_after]


for lb, la in [("Cap_200pct", "Cap_200"), ("Cap_300pct_Default", "Cap_300 (paper)"), ("Uncapped", "Uncapped")]:
    add(f"Mean Fluoride share %, {la}", lambda r, lb=lb, la=la: cap(r, lb, la, "Mean_Fluoride_Contribution_Pct", "mean_fluoride_share_pct"), CP)
    add(f"Maximum WQI, {la} (before: monthly means; after: records)", lambda r, lb=lb, la=la: cap(r, lb, la, "Max_WQI", "record_wqi_max"), CP)
add("Records where the 300 cap binds", lambda r: cap(r, "", "Cap_300 (paper)", "", "records_where_cap_binds"), CP)


def main() -> None:
    df = pd.DataFrame(ROWS)
    out = ROOT / "reproducibility_results"
    df.to_csv(out / "BEFORE_AFTER.csv", index=False)
    lines = ["# Before and after the 2026-12-02 corrections", "",
             "Generated by `src/paper/compare_before_after.py` from result files only.",
             "Original = `archive/before_2026-12-02/` (results before any correction). "
             "With date corrections = `archive/with_date_corrections_2026-12-02/` (all fixes, collection "
             "dates corrected). Current = current outputs (all fixes, collection dates used as stored). "
             f"'{NA}' = the quantity did not exist in that version.", ""]
    for sec, g in df.groupby("section", sort=False):
        lines += [f"## {sec}", "", "| Quantity | Original | With date corrections | Current | Source |", "|---|---|---|---|---|"]
        lines += [f"| {q} | {b} | {c} | {a} | `{s}` |" for q, b, c, a, s in
                  zip(g.quantity, g.before, g.with_date_corrections, g.after, g.source)]
        lines.append("")
    (out / "BEFORE_AFTER.md").write_text("\n".join(lines), encoding="utf-8")
    changed = (df.before != df.after).sum()
    print(f"{len(df)} quantities, {changed} differ. Wrote {out / 'BEFORE_AFTER.md'}")


if __name__ == "__main__":
    main()
