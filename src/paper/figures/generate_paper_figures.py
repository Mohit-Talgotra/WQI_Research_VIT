"""Generate the figures for paper version 2 (IEEE Access revision, Oct 2026).

This script only READS result files written by the analysis scripts (run_all.py runs
them first) and plots them. It fits no model. Every number shown comes from those files. Every figure is written
as 300 dpi PNG and PDF to figures/paper_v2/ (supplementary ones to
figures/paper_v2/supplementary/).

Style rules (plan section 4.4): no in-figure titles, call-outs or value labels, no
abbreviations in axis/legend/tick labels, one fixed colour/marker per model,
observed values always black, panel letters under each panel.

Run:  python src/paper/figures/generate_paper_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "src" / "data"
REPRO = ROOT / "reproducibility_results"
OUT = ROOT / "figures" / "paper_v2"
SUPP = OUT / "supplementary"
OUT.mkdir(parents=True, exist_ok=True)
SUPP.mkdir(parents=True, exist_ok=True)

SINGLE = 3.5   # IEEE single column (in)
DOUBLE = 7.16  # IEEE double column (in)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.4,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# ---------------------------------------------------------------------------
# Shared vocabulary: full words only (plan 4.3 / comment C11)
# ---------------------------------------------------------------------------
LABELS = {
    "KNN": "K-Nearest Neighbours",
    "KNN_full": "K-Nearest Neighbours (parameters and year)",
    "KNN_param": "K-Nearest Neighbours (parameters only)",
    "GradientBoosting": "Gradient Boosting",
    "RandomForest": "Random Forest",
    "LinearRegression": "Linear Regression",
    "MeanBaseline": "Training mean",
    "Persistence": "Persistence (last observation)",
    "KalmanPersistence": "Kalman persistence",
    "ParameterCatBoostDefault": "Parameter-first CatBoost (default)",
    "ParameterCatBoostTuned": "Parameter-first CatBoost (tuned)",
    "DirectCatBoost": "Direct CatBoost",
    "GAM": "Generalised Additive Model",
    "Hierarchical": "Hierarchical state-space model",
    "SeasonalMean": "Seasonal mean",
    "LocationMean": "Location mean",
    "pH_mean": "pH",
    "TDS_mean": "Total Dissolved Solids",
    "Hardness_mean": "Total Hardness",
    "Chloride_mean": "Chloride",
    "Fluoride_mean": "Fluoride",
    "Alkalinity_mean": "Total Alkalinity",
    "Sulphate_mean": "Sulphate",
    "Nitrate_mean": "Nitrate",
    "WQI_mean": "Water Quality Index",
    "RMSE": "Root Mean Squared Error",
    "R2": "Coefficient of Determination",
    "MAE": "Mean Absolute Error",
}

# Fixed style per model, readable in greyscale (colour + marker + line style)
STYLE = {
    # temporal forecasting models (Okabe-Ito palette)
    "Persistence": dict(color="#E69F00", marker="s", ls="--"),
    "KalmanPersistence": dict(color="#B15928", marker="h", ls="--"),
    "ParameterCatBoostDefault": dict(color="#0072B2", marker="o", ls="-"),
    "ParameterCatBoostTuned": dict(color="#56B4E9", marker="^", ls="-."),
    "DirectCatBoost": dict(color="#D55E00", marker="D", ls=":"),
    "GAM": dict(color="#009E73", marker="v", ls="-"),
    "Hierarchical": dict(color="#CC79A7", marker="P", ls="--"),
    "SeasonalMean": dict(color="#999999", marker="x", ls=":"),
    "LocationMean": dict(color="#8C564B", marker="*", ls="-."),
    # spatial / 2024 holdout models
    "KNN": dict(color="#332288", marker="o", ls="-"),
    "KNN_full": dict(color="#332288", marker="o", ls="-"),
    "KNN_param": dict(color="#6F62C4", marker="o", ls="--"),
    "GradientBoosting": dict(color="#882255", marker="s", ls="-"),
    "RandomForest": dict(color="#117733", marker="^", ls="-"),
    "LinearRegression": dict(color="#B8A14A", marker="D", ls="-"),
    "MeanBaseline": dict(color="#AAAAAA", marker="x", ls=":"),
}
OBS = dict(color="black", marker="o", ls="-", lw=1.6, ms=3)
TWO_TONE = ("#4d4d4d", "#bdbdbd")  # Han-style plain bars

BLOCKS = ["Salem", "Ayodhiyapattanam", "Panamarathupatti", "Veerapandi", "Yercaud"]
BLOCK_STYLE = {
    "Salem": dict(color="#0072B2", marker="o"),
    "Ayodhiyapattanam": dict(color="#D55E00", marker="s"),
    "Panamarathupatti": dict(color="#009E73", marker="^"),
    "Veerapandi": dict(color="#CC79A7", marker="D"),
    "Yercaud": dict(color="#E69F00", marker="v"),
}
PARAMS = ["pH_mean", "TDS_mean", "Hardness_mean", "Chloride_mean", "Fluoride_mean",
          "Alkalinity_mean", "Sulphate_mean", "Nitrate_mean"]
STANDARDS = {"pH_mean": (8.5, 7.0), "TDS_mean": (500, 0), "Hardness_mean": (200, 0),
             "Chloride_mean": (250, 0), "Fluoride_mean": (1.0, 0), "Alkalinity_mean": (200, 0),
             "Sulphate_mean": (200, 0), "Nitrate_mean": (45, 0)}
SUBINDEX_CAP = 300.0

TEMPORAL_ORDER = ["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost",
                  "GAM", "Hierarchical", "SeasonalMean", "LocationMean"]


def letter(i: int) -> str:
    return f"({'abcdefghijklmnop'[i]})"


def panel_xlabel(ax, text: str, i: int) -> None:
    """Axis label with the panel letter underneath it (as in both reference papers)."""
    ax.set_xlabel(f"{text}\n{letter(i)}" if text else letter(i))


def save(fig, name: str, folder: Path = OUT) -> None:
    fig.savefig(folder / f"{name}.png")
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)
    print("  saved", (folder / name).relative_to(ROOT))


def subindex(values: pd.Series, param: str) -> pd.Series:
    sn, vi = STANDARDS[param]
    return (100.0 * (values - vi) / (sn - vi)).clip(0, SUBINDEX_CAP)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
MONTHLY = pd.read_csv(DATA / "monthly_wqi_parameter_dataset.csv", parse_dates=["Date"])


def load_holdout() -> pd.DataFrame:
    keys = ["Date", "Block", "Location"]
    det = pd.read_csv(DATA / "forecasting_parameters" / "holdout_predictions_detail.csv")
    gam = pd.read_csv(DATA / "forecasting_gam" / "gam_holdout_predictions.csv")
    hss = pd.read_csv(REPRO / "hierarchical_state_space" / "hierarchical_holdout_predictions.csv")
    hss["model"] = "Hierarchical"
    long = pd.concat([det, gam, hss[det.columns]], ignore_index=True)
    long = long[long.model.isin(TEMPORAL_ORDER)]
    long["Date"] = pd.to_datetime(long["Date"])
    wide = long.pivot_table(index=keys, columns="model", values="Predicted_WQI").reset_index()
    actual = long.groupby(keys)["Actual_WQI"].agg(["min", "max"]).reset_index()
    assert np.allclose(actual["min"], actual["max"]), "actual values disagree across files"
    wide = wide.merge(actual.rename(columns={"min": "Actual"})[keys + ["Actual"]], on=keys)
    assert wide[TEMPORAL_ORDER].notna().all().all(), "models were scored on different holdout rows"
    return wide.sort_values(["Block", "Date", "Location"]).reset_index(drop=True)


HOLD = load_holdout()


# ---------------------------------------------------------------------------
# A. Data and preprocessing
# ---------------------------------------------------------------------------
def gaussian_kde_1d(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    h = 1.06 * x.std(ddof=1) * len(x) ** (-1 / 5)  # Silverman's rule of thumb
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(1) / (len(x) * h * np.sqrt(2 * np.pi))


def fig_wqi_density():
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.2), sharex=True)
    grid = np.linspace(0, 280, 600)
    groups = [(b, MONTHLY[MONTHLY.Block == b]) for b in BLOCKS] + [("All five blocks", MONTHLY)]
    for i, (ax, (name, g)) in enumerate(zip(axes.flat, groups)):
        dens = gaussian_kde_1d(g.WQI_mean.values, grid)
        ax.fill_between(grid, dens, color="#d9d9d9", lw=0)
        ax.plot(grid, dens, color="black", lw=0.9)
        ax.axvline(100, color="black", ls="--", lw=0.8)
        ax.set_xlim(0, 280)
        ax.set_ylabel("Density")
        ax.tick_params(labelbottom=True)
        panel_xlabel(ax, f"Water Quality Index\n{name} (n = {len(g)})", i)
    fig.tight_layout(h_pad=0.6)
    save(fig, "F02_wqi_density_by_block")


def fig_subindex_box():
    fig, axes = plt.subplots(3, 2, figsize=(DOUBLE, 7.2), sharey=True)
    groups = [(b, MONTHLY[MONTHLY.Block == b]) for b in BLOCKS] + [("All five blocks", MONTHLY)]
    names = [LABELS[p] for p in PARAMS]
    for i, (ax, (name, g)) in enumerate(zip(axes.flat, groups)):
        data = [subindex(g[p], p).dropna().values for p in PARAMS]
        ax.boxplot(data, widths=0.55, patch_artist=True,
                   boxprops=dict(facecolor="#d9d9d9", edgecolor="black", lw=0.6),
                   medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.6),
                   capprops=dict(lw=0.6),
                   flierprops=dict(marker="o", ms=2, mfc="none", mec="black", mew=0.4))
        ax.axhline(100, color="black", ls="--", lw=0.7)
        ax.set_xticks(range(1, 9))
        ax.set_xticklabels(names, rotation=35, ha="right")
        ax.set_ylabel("Sub-index (percent)")
        ax.set_ylim(-5, 310)
        panel_xlabel(ax, f"{name} (n = {len(g)} location-months)", i)
        ax.yaxis.set_tick_params(labelleft=True)
    fig.tight_layout(h_pad=0.8)
    save(fig, "F03_subindex_boxplots_by_block")


def fig_correlation():
    cols = PARAMS + ["WQI_mean"]
    corr = MONTHLY[cols].corr(method="pearson")
    corr.to_csv(OUT / "F04_correlation_matrix_values.csv")
    n = len(cols)
    mask = np.triu(np.ones((n, n), bool), k=1)
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.72, 4.3))
    shown = np.ma.array(corr.values, mask=mask)
    im = ax.imshow(shown, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    names = [LABELS[c] for c in cols]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=40, ha="right"); ax.set_yticklabels(names)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Pearson correlation coefficient")
    cb.outline.set_linewidth(0.5)
    save(fig, "F04_correlation_matrix")


def pairwise_acf(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    obs = ~np.isnan(x)
    mu, var = np.nanmean(x), np.nanvar(x)
    acf, npairs = [], []
    for k in range(1, max_lag + 1):
        a, b = x[:-k], x[k:]
        ok = ~np.isnan(a) & ~np.isnan(b)
        npairs.append(ok.sum())
        acf.append(np.mean((a[ok] - mu) * (b[ok] - mu)) / var if ok.sum() >= 6 else np.nan)
    return np.array(acf), np.array(npairs)


def fig_acf():
    months = pd.date_range(MONTHLY.Date.min(), MONTHLY.Date.max(), freq="MS")
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.2), sharey=True)
    groups = [(b, MONTHLY[MONTHLY.Block == b]) for b in BLOCKS] + [("All five blocks", MONTHLY)]
    rows = []
    max_lag = 12
    for i, (ax, (name, g)) in enumerate(zip(axes.flat, groups)):
        s = g.groupby("Date").WQI_mean.mean().reindex(months).values
        acf, npairs = pairwise_acf(s, max_lag)
        n_obs = int((~np.isnan(s)).sum())
        lags = np.arange(1, max_lag + 1)
        ax.vlines(lags, 0, np.nan_to_num(acf), color="black", lw=1.0)
        ax.plot(lags, acf, "o", color="black", ms=2.5)
        band = 1.96 / np.sqrt(n_obs)
        ax.axhspan(-band, band, color="#e0e0e0", lw=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(lags)
        ax.set_ylim(-1, 1)
        ax.set_ylabel("Autocorrelation")
        ax.yaxis.set_tick_params(labelleft=True)
        panel_xlabel(ax, f"Lag (months)\n{name} ({n_obs} of {len(months)} months)", i)
        rows += [dict(group=name, lag=int(k), acf=a, n_pairs=int(p), n_obs_months=n_obs)
                 for k, a, p in zip(lags, acf, npairs)]
    pd.DataFrame(rows).to_csv(OUT / "F05_acf_values.csv", index=False)
    fig.tight_layout(h_pad=0.6)
    save(fig, "F05_acf_block_mean_wqi")


def fig_sparsity():
    months = pd.date_range("2022-01-01", MONTHLY.Date.max(), freq="MS")
    locs = (MONTHLY[["Block", "Location"]].drop_duplicates()
            .assign(o=lambda d: d.Block.map({b: i for i, b in enumerate(BLOCKS)}))
            .sort_values(["o", "Location"]))
    pres = np.zeros((len(locs), len(months)))
    idx = {(r.Block, r.Location): i for i, r in enumerate(locs.itertuples())}
    midx = {m: j for j, m in enumerate(months)}
    for r in MONTHLY.itertuples():
        pres[idx[(r.Block, r.Location)], midx[r.Date]] = 1
    fig, ax = plt.subplots(figsize=(DOUBLE, 4.6))
    ax.imshow(pres, aspect="auto", cmap=matplotlib.colors.ListedColormap(["white", "black"]),
              interpolation="nearest")
    ax.grid(False)
    bounds = locs.groupby("o").size().cumsum().values
    starts = np.r_[0, bounds[:-1]]
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color="#7f7f7f", lw=0.6)
    ax.set_yticks((starts + bounds) / 2 - 0.5)
    ax.set_yticklabels([f"{b} ({n})" for b, n in zip(BLOCKS, bounds - starts)])
    ticks = [j for j, m in enumerate(months) if m.month in (1, 7)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([months[j].strftime("%b %Y") for j in ticks], rotation=0)
    ax.axvline(midx[pd.Timestamp("2025-01-01")] - 0.5, color="black", ls="--", lw=0.8)
    ax.set_xlabel("Month")
    ax.set_ylabel("Monitoring location, grouped by block (number of locations)")
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    save(fig, "F06_sparsity_matrix")


# ---------------------------------------------------------------------------
# B. Methodology diagrams (drawn with matplotlib so fonts match the plots)
# ---------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc="white", fs=7.2, lw=0.7, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec="black", lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, lw=0.7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="black", mutation_scale=7,
                                shrinkA=0, shrinkB=0))


def blank_axes(fig_w, fig_h):
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def fig_framework():
    fig, ax = blank_axes(DOUBLE, 5.0)
    grey = "#efefef"
    W = 0.42
    box(ax, 0.5, 0.94, W, 0.07, "Raw laboratory workbooks\nfive blocks of Salem District, 2022 to 2025", grey)
    box(ax, 0.5, 0.83, W, 0.08, "Ingestion and cleaning\nheader detection, column harmonisation,\ndate checks, numeric coercion")
    box(ax, 0.5, 0.715, W, 0.07, "Record-level Water Quality Index\nBureau of Indian Standards limits, sub-index cap of 300")
    n_loc = MONTHLY.groupby(["Block", "Location"]).ngroups
    box(ax, 0.5, 0.605, W, 0.07, f"Monthly location panel\n{n_loc} locations, {len(MONTHLY)} observed location-months", grey)
    for y0, y1 in [(0.905, 0.87), (0.79, 0.75), (0.68, 0.64)]:
        arrow(ax, 0.5, y0, 0.5, y1)
    # side branches
    box(ax, 0.13, 0.605, 0.22, 0.09, "Exploratory analysis\ndistributions, correlation,\nsparsity, autocorrelation")
    box(ax, 0.87, 0.605, 0.22, 0.09, "Trend analysis\nMann-Kendall test, Sen's slope,\nmixed-effects models")
    arrow(ax, 0.29, 0.605, 0.24, 0.605); arrow(ax, 0.71, 0.605, 0.76, 0.605)
    # forecasting evaluation (the spatial and annual tracks were removed from the paper on 2026-12-02)
    ys = 0.37
    n_hold = len(HOLD)
    arrow(ax, 0.5, 0.57, 0.5, ys + 0.075)
    box(ax, 0.5, ys, 0.36, 0.15, "Forecasting holdout\ncausal gap filling and lag features\n"
        f"rolling-origin validation, train to December 2024\ntest on {n_hold} observed rows of 2025")
    arrow(ax, 0.5, ys - 0.075, 0.5, 0.15)
    box(ax, 0.5, 0.095, 0.62, 0.1, "Evaluation against naive baselines\nRoot Mean Squared Error, Mean Absolute Error, "
        "Coefficient of Determination,\nlocation-block bootstrap intervals", grey)
    save(fig, "F09_overall_framework")


def fig_forecast_design():
    fig, ax = blank_axes(DOUBLE, 3.0)
    grey = "#efefef"
    box(ax, 0.5, 0.9, 0.7, 0.12,
        "Features at each forecast origin (observed months only as targets)\n"
        "three most recent values of each parameter and of the index, months since each value,\n"
        "calendar terms, block and location, per-location Sen's slopes from training data", grey)
    xl, xr = 0.27, 0.73
    arrow(ax, 0.4, 0.84, xl, 0.735); arrow(ax, 0.6, 0.84, xr, 0.735)
    ax.text(xl, 0.775 + 0.0, "", ha="center")
    box(ax, xl, 0.68, 0.36, 0.1, "Parameter-first design\neight CatBoost regressors, one per parameter")
    box(ax, xl, 0.5, 0.36, 0.09, "Forecast concentrations of the\neight parameters")
    box(ax, xl, 0.33, 0.36, 0.09, "Water Quality Index formula\n(Equations 1 to 3)")
    box(ax, xr, 0.68, 0.36, 0.1, "Direct design\none CatBoost regressor")
    for x, a, b in [(xl, 0.63, 0.545), (xl, 0.455, 0.375), (xr, 0.63, 0.205)]:
        arrow(ax, x, a, x, b)
    arrow(ax, xl, 0.285, xl, 0.205)
    box(ax, 0.5, 0.15, 0.7, 0.1, "Forecast Water Quality Index, compared with persistence, seasonal mean,\n"
        "location mean, Generalised Additive Model and hierarchical state-space model", grey)
    save(fig, "F10_parameter_first_vs_direct")


def crossplot(ax, actual, pred, key, i, lim, xlabel="Observed Water Quality Index"):
    st = STYLE[key]
    ax.plot(lim, lim, color="black", ls="--", lw=0.7)
    ax.scatter(actual, pred, s=11, marker=st["marker"], color=st["color"], edgecolors="black",
               linewidths=0.3, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_ylabel("Predicted Water Quality Index")
    panel_xlabel(ax, f"{xlabel}\n{LABELS[key]}", i)


SEQ_YLIM = (np.floor(min(HOLD.Actual.min(), HOLD[TEMPORAL_ORDER].min().min()) / 10) * 10,
            np.ceil(max(HOLD.Actual.max(), HOLD[TEMPORAL_ORDER].max().max()) / 10) * 10)


def grid_for(n, height_per_row):
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(DOUBLE, height_per_row * rows))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def sequence_fig(models, name):
    blocks = [b for b in BLOCKS if b in set(HOLD.Block)]
    fig, axes = grid_for(len(blocks), 2.4)
    for i, (ax, b) in enumerate(zip(axes.flat, blocks)):
        g = HOLD[HOLD.Block == b].sort_values(["Date", "Location"])
        x = np.arange(1, len(g) + 1)
        ax.plot(x, g.Actual, label="Observed", **OBS, zorder=5)
        for m in models:
            st = STYLE[m]
            ax.plot(x, g[m], color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.6, lw=0.8,
                    label=LABELS[m])
        ax.set_ylabel("Water Quality Index")
        ax.set_ylim(SEQ_YLIM)  # same scale in every panel of both sequence figures
        ax.set_xlim(0.5, len(g) + 0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        panel_xlabel(ax, f"Holdout sample in date order, {b} (n = {len(g)})", i)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6)
    save(fig, name)


def fig_2025_crossplots():
    lim = (0, 160)
    fig, axes = plt.subplots(3, 3, figsize=(DOUBLE, 7.0))
    for i, (ax, m) in enumerate(zip(axes.flat, TEMPORAL_ORDER)):
        crossplot(ax, HOLD.Actual, HOLD[m].clip(*lim), m, i, lim)
        if i % 3:
            ax.set_ylabel("")
    fig.tight_layout(h_pad=1.2, w_pad=0.4)
    save(fig, "F20_2025_holdout_crossplots")


def short(m):
    return (LABELS[m].replace("Parameter-first CatBoost ", "Parameter-first\nCatBoost ")
            .replace("Persistence (last observation)", "Persistence\n(last observation)")
            .replace("Kalman persistence", "Kalman\npersistence")
            .replace("Generalised Additive Model", "Generalised\nAdditive Model")
            .replace("Hierarchical state-space model", "Hierarchical\nstate-space")
            .replace("Direct CatBoost", "Direct\nCatBoost").replace("Seasonal mean", "Seasonal\nmean")
            .replace("Location mean", "Location\nmean"))


def fig_sq_error_box():
    blocks = [b for b in BLOCKS if b in set(HOLD.Block)]
    groups = [(b, HOLD[HOLD.Block == b]) for b in blocks]
    fig, axes = grid_for(len(groups), 2.8)
    for i, (ax, (b, g)) in enumerate(zip(axes.flat, groups)):
        data = [((g[m] - g.Actual) ** 2).values for m in TEMPORAL_ORDER]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="black", lw=1.0),
                        whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                        flierprops=dict(marker="o", ms=2, mfc="none", mec="black", mew=0.4))
        for p, m in zip(bp["boxes"], TEMPORAL_ORDER):
            p.set(facecolor=STYLE[m]["color"], alpha=0.6, edgecolor="black", lw=0.6)
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(TEMPORAL_ORDER) + 1))
        ax.set_xticklabels([short(m) for m in TEMPORAL_ORDER], rotation=90, fontsize=6.4)
        ax.set_ylabel("Squared error (logarithmic scale)")
        ax.yaxis.set_tick_params(labelleft=True)
        panel_xlabel(ax, f"{b} (n = {len(g)})", i)
    fig.tight_layout(h_pad=0.6)
    save(fig, "F21_2025_squared_error_boxplots")


def fig_error_per_sample():  # F22, supplementary
    g = HOLD.sort_values(["Date", "Block", "Location"])
    fig, axes = plt.subplots(5, 2, figsize=(DOUBLE, 8.2), sharey=True, sharex=True)
    axes.flat[-1].set_visible(False)
    x = np.arange(1, len(g) + 1)
    for i, (ax, m) in enumerate(zip(axes.flat, TEMPORAL_ORDER)):
        ax.bar(x, g[m] - g.Actual, color=STYLE[m]["color"], width=0.8)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_ylabel("Error")
        ax.tick_params(labelbottom=True)
        panel_xlabel(ax, f"Holdout sample in date order, {LABELS[m]}", i)
    fig.tight_layout(h_pad=0.4)
    save(fig, "S2_2025_error_per_sample", SUPP)


def fig_error_hist():
    errs = {m: (HOLD[m] - HOLD.Actual).values for m in TEMPORAL_ORDER}
    lo = np.floor(min(e.min() for e in errs.values()) / 5) * 5
    hi = np.ceil(max(e.max() for e in errs.values()) / 5) * 5
    bins = np.arange(lo, hi + 5, 5)
    fig, axes = plt.subplots(3, 3, figsize=(DOUBLE, 5.4), sharey=True, sharex=True)
    for i, (ax, m) in enumerate(zip(axes.flat, TEMPORAL_ORDER)):
        ax.hist(errs[m], bins=bins, color=STYLE[m]["color"], edgecolor="black", lw=0.4)
        ax.axvline(0, color="black", ls="--", lw=0.7)
        ax.tick_params(labelbottom=True)
        if i % 3 == 0:
            ax.set_ylabel("Number of samples")
        panel_xlabel(ax, f"Error (predicted minus observed)\n{LABELS[m]}", i)
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, "F23_2025_error_histograms")


def fig_2025_bars():
    def metrics(m):
        e = HOLD[m] - HOLD.Actual
        sst = ((HOLD.Actual - HOLD.Actual.mean()) ** 2).sum()
        return np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / sst
    ci = pd.read_csv(REPRO / "holdout_bootstrap_ci.csv").set_index("model")
    rows = []
    for m in TEMPORAL_ORDER:
        r, r2 = metrics(m)
        lo, hi = (ci.loc[m, "ci_2.5"], ci.loc[m, "ci_97.5"]) if m in ci.index else (np.nan, np.nan)
        if m in ci.index:
            assert abs(ci.loc[m, "rmse"] - r) < 1e-6
        rows.append(dict(model=m, rmse=r, r2=r2, ci_lo=lo, ci_hi=hi))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "F24_2025_values.csv", index=False)
    d = d.sort_values("rmse").reset_index(drop=True)
    x = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.9))
    baseline = ("Persistence", "KalmanPersistence")
    a1.bar(x, d.rmse, 0.6, color=[TWO_TONE[1] if m in baseline else TWO_TONE[0] for m in d.model],
           edgecolor="black", lw=0.4)
    has = d.ci_lo.notna()
    a1.errorbar(x[has], d.rmse[has], yerr=[d.rmse[has] - d.ci_lo[has], d.ci_hi[has] - d.rmse[has]],
                fmt="none", ecolor="black", elinewidth=0.6, capsize=2)
    a1.set_ylabel("Root Mean Squared Error")
    a2.bar(x, d.r2, 0.6, color=[TWO_TONE[1] if m in baseline else TWO_TONE[0] for m in d.model],
           edgecolor="black", lw=0.4)
    a2.axhline(0, color="black", lw=0.6)
    a2.set_ylabel("Coefficient of Determination")
    for i, a in enumerate((a1, a2)):
        a.set_xticks(x); a.set_xticklabels([short(m) for m in d.model], rotation=90, fontsize=6.4)
        panel_xlabel(a, "", i)
    fig.tight_layout(w_pad=1.5)
    save(fig, "F24_2025_rmse_r2_bars")


if __name__ == "__main__":
    print("Writing figures to", OUT.relative_to(ROOT))
    fig_wqi_density()
    fig_subindex_box()
    fig_correlation()
    fig_acf()
    fig_sparsity()
    fig_framework()
    fig_forecast_design()
    sequence_fig(["Persistence", "KalmanPersistence", "ParameterCatBoostDefault", "ParameterCatBoostTuned", "DirectCatBoost"],
                 "F18_2025_sequences_catboost")
    sequence_fig(["Persistence", "GAM", "Hierarchical", "SeasonalMean", "LocationMean"],
                 "F19_2025_sequences_other")
    fig_2025_crossplots()
    fig_sq_error_box()
    fig_error_per_sample()
    fig_error_hist()
    fig_2025_bars()
    print("done")
