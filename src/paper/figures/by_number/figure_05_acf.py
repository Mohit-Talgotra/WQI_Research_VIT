"""Figure 5: autocorrelation of the block-mean monthly WQI.

Reads src/data/monthly_wqi_parameter_dataset.csv (written by src/paper/preprocessing/monthly.py)
and saves figures/paper_numbered/Figure_05_acf.png and .pdf, with the values in
Figure_05_acf_values.csv.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"
DOUBLE = 180 / 25.4  # 180 mm manuscript width (in)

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
    "savefig.bbox": None,
    "savefig.pad_inches": 0.02,
})

BLOCKS = ["Salem", "Ayodhiyapattanam", "Panamarathupatti", "Veerapandi", "Yercaud"]

COLORS = {
    "Salem": "#4472C4",
    "Ayodhiyapattanam": "#ED7D31",
    "Panamarathupatti": "#70AD47",
    "Veerapandi": "#8064A2",
    "Yercaud": "#17A2A4",
    "All five blocks": "#C00000",
}

# Panel letter "(a)", "(b)", ... for panel index i.
def letter(i: int) -> str:
    return f"({'ABCDEFGHIJKLMNOP'[i]})"


# Set the x label with the panel letter underneath.
def panel_xlabel(ax, text: str, i: int) -> None:
    """Axis label with the panel letter underneath it (as in both reference papers)."""
    ax.set_xlabel(f"{text}\n{letter(i)}" if text else letter(i))


# Save a figure as PNG and PDF and close it.
def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", (OUT / name).relative_to(ROOT))


# Observed monthly panel: source of every data-description figure.
MONTHLY = pd.read_csv(ROOT / "src" / "data" / "monthly_wqi_parameter_dataset.csv", parse_dates=["Date"])


# Autocorrelation at lags 1..max_lag using only pairs where both months are observed (Eq. 5).
def pairwise_acf(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    obs = ~np.isnan(x)
    mu, var = np.nanmean(x), np.nanvar(x)
    acf, npairs = [], []
    for k in range(1, max_lag + 1):
        a, b = x[:-k], x[k:]
        ok = ~np.isnan(a) & ~np.isnan(b)
        npairs.append(ok.sum())
        # Lags with fewer than 6 observed pairs are left blank.
        acf.append(np.mean((a[ok] - mu) * (b[ok] - mu)) / var if ok.sum() >= 6 else np.nan)
    return np.array(acf), np.array(npairs)


# Figure 5: ACF of the block-mean monthly WQI with the +/-1.96/sqrt(M) band.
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
        color = COLORS[name]

        # Confidence interval
        band = 1.96 / np.sqrt(n_obs)

        ax.axhspan(
            -band, band,
            color="#DCE6F1",
            alpha=0.8,
            lw=0,
            zorder=0,
        )

        # ACF stems
        ax.vlines(
            lags, 0, np.nan_to_num(acf),
            color=color,
            lw=1.2,
            zorder=2,
        )

        # ACF markers
        ax.plot(
            lags, acf,
            "o",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.35,
            ms=3.5,
            zorder=3,
        )

        # Zero reference line
        ax.axhline(
            0,
            color="#444444",
            lw=0.7,
            zorder=1,
        )

        ax.set_xticks(lags)
        ax.set_ylim(-1, 1)
        ax.set_ylabel("Autocorrelation")
        ax.yaxis.set_tick_params(labelleft=True)

        panel_xlabel(
            ax,
            f"Lag (months)\n{name} ({n_obs} of {len(months)} months)",
            i,
        )

        rows += [
            dict(
                group=name,
                lag=int(k),
                acf=a,
                n_pairs=int(p),
                n_obs_months=n_obs,
            )
            for k, a, p in zip(lags, acf, npairs)
        ]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "Figure_05_acf_values.csv", index=False)
    fig.tight_layout(h_pad=0.6)
    save(fig, "Figure_05_acf")


fig_acf()
