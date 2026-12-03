"""Regenerate every result, table input and figure used in the paper, in order.

Usage (from anywhere, with the project's Python environment):
    python run_all.py              # full run (about 30-60 minutes; the CatBoost models dominate)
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
    # figures and the before/after report
    "src/paper/figures/generate_paper_figures.py",
    "src/paper/figures/fig7_forecast_benchmark.py",
    "src/paper/compare_before_after.py",
    "src/paper/compare_fix_hierarchical_gam.py",
]
# one-file-per-item scripts: each paper table (reproducibility_results/paper_tables/) and
# figure (figures/paper_numbered/) on its own, from the results above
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
