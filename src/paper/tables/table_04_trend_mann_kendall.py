"""Table 4: global Mann-Kendall trend tests for the observed and interpolated monthly series."""
from _common import read, save

d = read("reproducibility_results/table1_trend_analysis/trend_summary_global.csv", "src/paper/analysis/trends/trend_analysis.py")
save(d[["Dataset", "Parameter", "Trend", "p_value", "z_stat", "sens_slope", "n_obs"]], "table_04_trend_mann_kendall")
