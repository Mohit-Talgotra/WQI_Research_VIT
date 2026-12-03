"""Figure 11: 2025-holdout RMSE with 95% bootstrap intervals for every forecaster."""
import subprocess
import sys

from _common import ROOT, draw, publish

draw("fig_2025_bars", "F24_2025_rmse_r2_bars", "Supplementary_2025_rmse_r2_bars")  # also writes the values Figure 11 reads
# separate process, so the style settings of generate_paper_figures do not leak into this figure
subprocess.run([sys.executable, str(ROOT / "src/paper/figures/fig7_forecast_benchmark.py")], check=True)
publish(ROOT / "figures/fig7_corrected_leakage_fix.png", "Figure_11_holdout_benchmark")
