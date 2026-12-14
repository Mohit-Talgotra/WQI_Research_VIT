"""Regenerate every result, table input and figure used in the paper, in order.

Usage (from anywhere, with the project's Python environment):
    python run_all.py              # full run (about 30-60 minutes; the CatBoost models dominate)
    python run_parallel.py         # same steps, with the slow independent ones side by side
    python run_all.py --from src/paper/forecasting/parameter_forecaster.py   # resume from a step

Each step is a separate script; the run stops at the first failure. The only input is the
workbooks in src/data/Water quality data- 5 blocks/.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    # data
    "src/paper/preprocessing/combine_water_quality.py",
    "src/paper/preprocessing/audit.py",
    "src/paper/preprocessing/monthly.py",
    "src/paper/preprocessing/interpolation.py",
    # annual Salem-block reconstruction: LOGO, SHAP and the 2024 holdout
    "src/paper/preprocessing/build_annual_dataset.py",
    "src/paper/analysis/annual/logo_knn_gb.py",
    "src/paper/analysis/annual/shap_attribution.py",
    "src/paper/analysis/annual/temporal_holdout.py",
    # trends and gap filling
    "src/paper/analysis/trends/trend_analysis.py",
    "src/paper/analysis/trends/temporal_mixed_effects.py",
    "src/paper/analysis/trends/balanced_panel_trend.py",
    "src/paper/analysis/sensitivity/imputation_masking_validation.py",
    "src/paper/analysis/sensitivity/run_cap_sensitivity.py",
    # forecasting
    "src/paper/forecasting/check_forecast_fixes.py",
    "src/paper/forecasting/parameter_forecaster.py",
    "src/paper/forecasting/gam_forecaster.py",
    "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py",
    "src/paper/analysis/forecast_eval/paired_bootstrap.py",
    "src/paper/analysis/forecast_eval/per_parameter_forecast_accuracy.py",
    "src/paper/analysis/sensitivity/ablation_sens_slope.py",
    "src/paper/analysis/sensitivity/two_pass_smoother_check.py",
]
# one file per paper table and per figure
# from the results above
STEPS += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/paper/tables").glob("table_*.py"))
STEPS += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/paper/figures/by_number").glob("[fs]*.py"))


def main() -> None:
    steps = STEPS
    if "--from" in sys.argv:
        start = sys.argv[sys.argv.index("--from") + 1].replace("\\", "/")
        steps = STEPS[STEPS.index(start):]
    total = time.time()
    for i, step in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {step}", flush=True)
        t = time.time()
        result = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"FAILED: {step} (exit code {result.returncode})")
        print(f"    done in {time.time() - t:.0f} s", flush=True)
    print(f"\nAll {len(steps)} steps finished in {(time.time() - total) / 60:.1f} min.")


if __name__ == "__main__":
    main()
