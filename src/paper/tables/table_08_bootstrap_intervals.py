"""Table 8: location-block bootstrap 95% intervals for holdout RMSE, and paired RMSE
differences from naive persistence and from Kalman persistence (negative = better)."""
from _common import read, save

made_by = "src/paper/analysis/forecast_eval/paired_bootstrap.py"
ci = read("reproducibility_results/holdout_bootstrap_ci.csv", made_by)[["model", "rmse", "ci_2.5", "ci_97.5", "n_rows", "n_locations"]]
for base, f in [("persistence", "holdout_paired_bootstrap_vs_persistence.csv"),
                ("kalman_persistence", "holdout_paired_bootstrap_vs_kalman_persistence.csv")]:
    p = read(f"reproducibility_results/{f}", made_by)[["model", "delta_rmse", "ci_lo", "ci_hi", "ci_excludes_0"]]
    ci = ci.merge(p.rename(columns={c: f"{c}_vs_{base}" for c in p.columns if c != "model"}), on="model", how="left")
save(ci.sort_values("rmse"), "table_08_bootstrap_intervals")
