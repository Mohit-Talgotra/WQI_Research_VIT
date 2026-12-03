"""Table 9: persistence mean absolute error on the 2025 holdout by months since the last observation."""
from _common import read, save

d = read("src/data/forecasting_parameters/persistence_by_gap_length.csv", "src/paper/forecasting/parameter_forecaster.py")
save(d, "table_09_persistence_by_gap")
