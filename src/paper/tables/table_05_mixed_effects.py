"""Table 5: fixed-effect time slopes from the linear mixed-effects models."""
from _common import read, save

d = read("src/data/analysis/mixed_effects_temporal_summary.csv", "src/paper/analysis/trends/temporal_mixed_effects.py")
save(d, "table_05_mixed_effects")
