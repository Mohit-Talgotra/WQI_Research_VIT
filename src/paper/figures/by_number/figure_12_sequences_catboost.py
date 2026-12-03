"""Figure 12: 2025 holdout sequences: persistence and the CatBoost models."""
from _common import draw

draw("sequence_fig", "F18_2025_sequences_catboost", "Figure_12_sequences_catboost", ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost"], "F18_2025_sequences_catboost")
