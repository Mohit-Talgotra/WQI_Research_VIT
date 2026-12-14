"""Run the same steps as run_all.py, with the slow independent ones side by side.

Usage (from anywhere, with the project's Python environment):
    python run_parallel.py

Stage 1 builds the data, one step at a time. Stage 2 runs three lanes at once; each lane runs its
own steps in order, and no lane reads a file another lane writes, so the numbers are the same as
with run_all.py:
    A  parameter-first CatBoost (the main forecaster), then the Sen's-slope ablation, which reads its
       tuned setting
    C  GAM, the hierarchical model and the forecast-fix checks
    D  the annual (LOGO, SHAP, 2024 holdout), trend and sensitivity analyses
Stage 3 runs what reads the results of several lanes (bootstrap tests, per-parameter accuracy),
then every table and figure, one step at a time.

The two-pass smoother check (the F9 sensitivity check, about as slow as the main forecaster) is not
run here; run it on its own after this finishes, when convenient:
    python src/paper/analysis/sensitivity/two_pass_smoother_check.py
No table or figure reads its output.

Each lane's output goes to logs/lane_<X>.log; the run stops after stage 2 if any lane failed.
Lane A trains CatBoost on all cores; the time saved comes from running C and D beside it.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

from run_all import ROOT, STEPS

TWO_PASS = "src/paper/analysis/sensitivity/two_pass_smoother_check.py"
STAGE1 = STEPS[:STEPS.index("src/paper/preprocessing/build_annual_dataset.py") + 1]
LANES = {
    "A": ["src/paper/forecasting/parameter_forecaster.py",
          "src/paper/analysis/sensitivity/ablation_sens_slope.py"],
    "C": ["src/paper/forecasting/gam_forecaster.py",
          "src/paper/analysis/forecast_eval/run_hierarchical_forecasting.py",
          "src/paper/forecasting/check_forecast_fixes.py"],
    "D": ["src/paper/analysis/annual/logo_knn_gb.py",
          "src/paper/analysis/annual/shap_attribution.py",
          "src/paper/analysis/annual/temporal_holdout.py",
          "src/paper/analysis/trends/trend_analysis.py",
          "src/paper/analysis/trends/temporal_mixed_effects.py",
          "src/paper/analysis/trends/balanced_panel_trend.py",
          "src/paper/analysis/sensitivity/imputation_masking_validation.py",
          "src/paper/analysis/sensitivity/run_cap_sensitivity.py"],
}
STAGE3 = ["src/paper/analysis/forecast_eval/paired_bootstrap.py",
          "src/paper/analysis/forecast_eval/per_parameter_forecast_accuracy.py"]
STAGE3 += STEPS[STEPS.index(TWO_PASS) + 1:]  # every table and figure script
LOGS = ROOT / "logs"

# Every run_all.py step except the two-pass check appears exactly once here.
_planned = [s.split()[0] for s in STAGE1 + sum(LANES.values(), []) + STAGE3]
assert sorted(_planned) == sorted(s for s in STEPS if s != TWO_PASS), "run_parallel.py is out of step with run_all.py"


# Run one step; its output goes to the given stream. Each lane works in its own folder under logs/
# so CatBoost's catboost_info/ files from two lanes do not collide (scripts use absolute paths).
def run_step(step: str, out, cwd: Path) -> bool:
    script, *args = step.split()
    return subprocess.run([sys.executable, str(ROOT / script), *args], cwd=cwd, stdout=out,
                          stderr=subprocess.STDOUT).returncode == 0


# Run steps one after another, printing each as it finishes; stop at the first failure.
def run_serial(steps: list[str]) -> None:
    for step in steps:
        print(f"  {step}", flush=True)
        t = time.time()
        if not run_step(step, None, ROOT):
            sys.exit(f"FAILED: {step}")
        print(f"    done in {time.time() - t:.0f} s", flush=True)


def main() -> None:
    total = time.time()
    LOGS.mkdir(exist_ok=True)
    print("Stage 1: data", flush=True)
    run_serial(STAGE1)

    print(f"\nStage 2: lanes {', '.join(LANES)} side by side (logs in {LOGS})", flush=True)
    failed: list[str] = []

    def lane(name: str, steps: list[str]) -> None:
        cwd = LOGS / f"lane_{name}"
        cwd.mkdir(exist_ok=True)
        with open(LOGS / f"lane_{name}.log", "w", encoding="utf-8") as log:
            for step in steps:
                t = time.time()
                log.write(f"\n===== {step}\n")
                log.flush()
                if not run_step(step, log, cwd):
                    failed.append(f"lane {name}: {step}")
                    print(f"  [{name}] FAILED {step} (see {log.name})", flush=True)
                    return
                print(f"  [{name}] {step} done in {time.time() - t:.0f} s", flush=True)

    threads = [threading.Thread(target=lane, args=item) for item in LANES.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit("FAILED: " + "; ".join(failed))

    print("\nStage 3: combined results, tables and figures", flush=True)
    run_serial(STAGE3)
    print(f"\nAll steps finished in {(time.time() - total) / 60:.1f} min.")


if __name__ == "__main__":
    main()
