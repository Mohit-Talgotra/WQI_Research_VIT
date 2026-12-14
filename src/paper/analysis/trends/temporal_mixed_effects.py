"""Table 5: linear mixed-effects time slopes, fitted on the OBSERVED monthly data.

Changed 2026-12-03: the models were fitted on the linearly interpolated panel, where filled months
count as observations and shrink the p-values. They now use only observed station-months.
For each target: random intercept and random slope by station; if that fit fails or does not
converge, a random-intercept-only model; the `Model` column says which was kept. Time is centred
at January 2023 (the slope is unchanged; it reduces intercept-slope collinearity).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[4]
OBSERVED_PATH = ROOT / 'src' / 'data' / 'monthly_wqi_parameter_dataset.csv'
OUTPUT_DIR = ROOT / 'src' / 'data' / 'analysis'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGETS = ['WQI_mean', 'Fluoride_mean', 'TDS_mean', 'Hardness_mean', 'Nitrate_mean']
FIT_COLS = ['Intercept_coef', 'Intercept_p_val', 'Decimal_Year_slope', 'Decimal_Year_p_val',
            'Random_Intercept_var', 'Random_Slope_var', 'Random_Covariance']


# Fit a mixed model target ~ time with a random intercept per station, plus a random slope if requested.
# The optimisers are tried in turn until one converges: the default (lbfgs) alone sometimes reports
# non-convergence on a fit that is fine, which would switch that target to the simpler model.
def fit(df: pd.DataFrame, target: str, random_slope: bool):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return smf.mixedlm(f'{target} ~ Decimal_Year', data=df, groups=df['Station'],
                           re_formula='~Decimal_Year' if random_slope else None).fit(method=['lbfgs', 'bfgs', 'powell'])


# Try random slope first, then random intercept only; keep the first model that converges.
def fit_lme_for_target(df: pd.DataFrame, target: str) -> dict:
    d = df.dropna(subset=[target])
    out = {'Parameter': target, 'n_obs': len(d), 'n_stations': d['Station'].nunique()}
    kept = None
    for model, slope in [('random slope', True), ('random intercept', False)]:
        try:
            r = fit(d, target, slope)
        except Exception as e:
            print(f'{target}: {model} failed: {e}')
            continue
        # A non-converged fit is kept only if nothing better is found; the Converged column reports it.
        if kept is None or r.converged:
            kept = (model, r)
        if r.converged:
            break
    if kept is None:
        return {**out, 'Model': 'none', **{c: np.nan for c in FIT_COLS}, 'Converged': False}
    model, r = kept
    cov = r.cov_re
    return {**out, 'Model': model,
            'Intercept_coef': float(r.fe_params['Intercept']), 'Intercept_p_val': float(r.pvalues['Intercept']),
            'Decimal_Year_slope': float(r.fe_params['Decimal_Year']), 'Decimal_Year_p_val': float(r.pvalues['Decimal_Year']),
            'Random_Intercept_var': float(cov.iloc[0, 0]),
            'Random_Slope_var': float(cov.iloc[1, 1]) if cov.shape[0] > 1 else 0.0,
            'Random_Covariance': float(cov.iloc[0, 1]) if cov.shape[0] > 1 else 0.0,
            'Converged': bool(r.converged)}


# Fit the LME for each target on observed station-months and save the results (Table 5).
def main() -> None:
    if not OBSERVED_PATH.exists():
        sys.exit(f'Observed monthly dataset not found at {OBSERVED_PATH}')
    df = pd.read_csv(OBSERVED_PATH, parse_dates=['Date'])
    df['Station'] = df['Block'].astype(str) + '|' + df['Location'].astype(str).str.strip()
    # Time centred at Jan 2023: slope unchanged, less intercept-slope collinearity.
    df['Decimal_Year'] = df['Date'].dt.year + (df['Date'].dt.month - 1) / 12.0 - 2023.0
    results = pd.DataFrame([fit_lme_for_target(df, t) for t in TARGETS])
    results.to_csv(OUTPUT_DIR / 'mixed_effects_temporal_summary.csv', index=False)
    sanitized = results.copy()
    sanitized.loc[~sanitized['Converged'], FIT_COLS] = np.nan
    sanitized.to_csv(OUTPUT_DIR / 'mixed_effects_converged_only.csv', index=False)
    print(results[['Parameter', 'Model', 'Decimal_Year_slope', 'Decimal_Year_p_val', 'Converged', 'n_obs']].to_string(index=False))


if __name__ == '__main__':
    main()
