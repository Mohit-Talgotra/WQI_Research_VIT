"""Table 10: Sen's slope feature ablation on the 2025 holdout (parameter-first CatBoost)."""
from _common import read, save

d = read("reproducibility_results/ablation_sens_slope/ablation_sens_slope_comparison.csv", "src/paper/analysis/sensitivity/ablation_sens_slope.py")
save(d, "table_10_sens_slope_ablation")
