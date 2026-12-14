"""F9 check: rerun the parameter forecaster with the old two-pass Kalman smoother as the lag source.

The paper pipeline fills gap months with the causal (forward-only) filter. Here the same
forecaster runs with the two-pass smoother, which also uses observations after each gap month,
to test the claim that the smoothed lag source made persistence look better than every model.
Only the parameter-first CatBoost models and Kalman persistence use the lag source; GAM,
hierarchical, DirectCatBoost and the other baselines are unchanged and are read from the main run.

Run after parameter_forecaster.py, gam_forecaster.py and run_hierarchical_forecasting.py.
Writes src/data/forecasting_parameters_two_pass/ and reproducibility_results/two_pass_smoother_check.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
import src.paper.forecasting.parameter_forecaster as pf  # noqa: E402
import src.paper.forecasting.temporal_features as tf  # noqa: E402

TWO_PASS_DIR = ROOT / "src" / "data" / "forecasting_parameters_two_pass"
OUT = ROOT / "reproducibility_results" / "two_pass_smoother_check.csv"


def run() -> None:
    tf.USE_SMOOTHER = True
    TWO_PASS_DIR.mkdir(parents=True, exist_ok=True)
    pf.OUTPUT_DIR = TWO_PASS_DIR
    pf.main()


def _main_run(fp_dir: Path) -> pd.DataFrame:
    """Holdout and rolling-origin RMSE of every forecaster, from the same files as Tables 8 and 9."""
    h = pd.read_json(ROOT / "reproducibility_results/hierarchical_state_space/hierarchical_summary.json", typ="series")
    hold = pd.concat([pd.read_csv(fp_dir / "holdout_comparison.csv"),
                      pd.read_csv(ROOT / "src/data/forecasting_gam/gam_holdout_comparison.csv"),
                      pd.DataFrame([{"model": "Hierarchical", "rmse": h.holdout_rmse}])])
    roll = pd.concat([pd.read_csv(fp_dir / "model_comparison.csv"),
                      pd.read_csv(ROOT / "src/data/forecasting_gam/gam_model_comparison.csv"),
                      pd.DataFrame([{"model": "Hierarchical", "mean_rmse": h.rolling_origin_mean_rmse}])])
    return hold[["model", "rmse"]].merge(roll[["model", "mean_rmse"]], on="model")


def compare() -> pd.DataFrame:
    """Same table for the main (filter) run and the two-pass run. GAM, hierarchical and the
    baselines that do not use the lag source are identical in both columns by construction."""
    f = _main_run(ROOT / "src/data/forecasting_parameters").set_index("model")
    t = _main_run(TWO_PASS_DIR).set_index("model")
    out = pd.DataFrame({"holdout_rmse_filter": f.rmse, "holdout_rmse_two_pass": t.rmse,
                        "rolling_rmse_filter": f.mean_rmse, "rolling_rmse_two_pass": t.mean_rmse})
    out = out.sort_values("holdout_rmse_two_pass").rename_axis("model").reset_index()
    out.to_csv(OUT, index=False)
    print(out.round(2).to_string(index=False))
    return out


if __name__ == "__main__":
    # --run-only: only the smoothed rerun (needs only the monthly panel, so it can run beside the main forecaster).
    # --compare-only: only the comparison (needs parameter_forecaster, gam_forecaster and the hierarchical run).
    if "--compare-only" not in sys.argv:
        run()
    if "--run-only" not in sys.argv:
        compare()
