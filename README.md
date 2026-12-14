# WQI Research (Salem District groundwater)

Code for the WQI paper: data ingestion, monthly panel, trend tests, forecasting and all paper
figures.

## Reproduce everything

```
uv sync
uv run python run_all.py
```

`run_all.py` runs every paper script in order, starting from the raw workbooks in
`src/data/Water quality data- 5 blocks/`, and finishes by writing
`reproducibility_results/BEFORE_AFTER.md` (every paper number before and after the
2026-12-02 corrections). No result file is edited by hand. The full run takes about
30–60 minutes; the CatBoost forecasting step dominates. To resume from a step:
`uv run python run_all.py --from src/paper/forecasting/parameter_forecaster.py`.

The only input is the raw workbooks; nothing else is fixed by hand.

See `CHANGES_2026-12-02.md` for what changed and why.

## One table or one figure at a time

After one full run, each paper table and figure also has its own script:

```
uv run python src/paper/tables/table_09_holdout_comparison.py
uv run python src/paper/figures/by_number/figure_16_holdout_benchmark.py
```

Tables are written to `reproducibility_results/paper_tables/table_XX_<name>.csv`, figures to
`figures/paper_numbered/Figure_XX_<name>.png/.pdf`. Each script holds all of its own code and
reads only the result files of the full run. A table script names the analysis script to run
if an input is missing. Tables 1–2 (literature,
abbreviations) and Figures 8–10 (GIS maps, made outside this repository) have no script.

## Layout

- `src/paper/` — every script the paper uses
  - `preprocessing/` — `combine_water_quality.py` (all workbooks → one CSV), `audit.py`
    (plausibility flags), `monthly.py` (record exclusions, monthly panel; dates used as stored, `CORRECT_DATES` switch),
    `interpolation.py` (linear and spline panels), `build_annual_dataset.py` (annual Salem-block
    dataset for LOGO, SHAP and the 2024 holdout)
  - `forecasting/` — `parameter_forecaster.py` (parameter-first CatBoost and baselines),
    `panel_forecaster.py` (direct CatBoost), `gam_forecaster.py`, `temporal_features.py`
  - `analysis/annual/` — `logo_knn_gb.py` (LOGO reconstruction), `shap_attribution.py`,
    `temporal_holdout.py` (train 2022–2023, test 2024)
  - `analysis/trends/`,
    `analysis/forecast_eval/`, `analysis/sensitivity/` — the paper's tables
  - `tables/` — one script per paper table (`table_03_…` to `table_12_…`)
  - `figures/by_number/` — one self-contained script per paper figure
  - `compare_before_after.py` — the before/after report (original vs current)
  - `compare_fix_hierarchical_gam.py` — the before/after report for the hierarchical and GAM fixes
  - `forecasting/check_forecast_fixes.py` — self-check of those fixes (run by `run_all.py`)
- `src/experiments/` — earlier exploratory code, not used for any paper number
- `src/data/` — only the raw workbooks and the files the pipeline reads or writes; `qc/` logs
  (exclusions, `date_swap_candidates.csv`). Unused older files are in `archive/unused_data_2026-12-02/`.
- `reproducibility_results/` — result files behind the paper's tables
- `figures/paper_numbered/` — the paper figures, by paper number (`figures/paper_v2/` holds older output of
  the removed all-in-one script)
- `archive/before_2026-12-02/` — code and results before the corrections (unchanged copy)
