"""Figure 4: observed location-months (sparsity matrix).

Reads src/data/monthly_wqi_parameter_dataset.csv (written by src/paper/preprocessing/monthly.py)
and saves figures/paper_numbered/Figure_04_sparsity.png and .pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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


# Figure 4: matrix of observed location-months, grouped by block.

# Figure 4: matrix of observed location-months, grouped by block.
def fig_sparsity():
    # Use the actual processed-data span. The current monthly panel begins in
    # February 2022; hard-coding January would add an unobserved month to the
    # station-month denominator without representing the study data.
    months = pd.date_range(MONTHLY.Date.min(), MONTHLY.Date.max(), freq="MS")

    locs = (
        MONTHLY[["Block", "Location"]]
        .drop_duplicates()
        .assign(o=lambda d: d.Block.map({b: i for i, b in enumerate(BLOCKS)}))
        .sort_values(["o", "Location"])
    )

    pres = np.zeros((len(locs), len(months)))

    idx = {
        (r.Block, r.Location): i
        for i, r in enumerate(locs.itertuples())
    }
    midx = {m: j for j, m in enumerate(months)}

    for r in MONTHLY.itertuples():
        pres[idx[(r.Block, r.Location)], midx[r.Date]] = 1

    # Coverage statistics
    total = pres.size
    observed = int(pres.sum())
    missing = total - observed
    coverage = 100 * observed / total

    # Identify months with no station sampled anywhere
    zero_months = np.where(pres.sum(axis=0) == 0)[0]

    # Figure and axis
    fig, ax = plt.subplots(figsize=(DOUBLE, 4.6))

    # Matrix: light gray = missing, navy blue = observed
    cmap = matplotlib.colors.ListedColormap([
        "#F1F3F5",
        "#244A73",
    ])

    ax.imshow(
        pres,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )

    ax.grid(False)

    # Highlight months with no station sampled using diagonal hatching
    for j in zero_months:
        ax.axvspan(
            j - 0.5,
            j + 0.5,
            facecolor="#E5E5E5",
            edgecolor="#999999",
            hatch="////",
            linewidth=0.0,
            zorder=3,
        )

    # Block boundaries and labels
    bounds = locs.groupby("o").size().cumsum().values
    starts = np.r_[0, bounds[:-1]]
    counts = bounds - starts

    for b in bounds[:-1]:
        ax.axhline(
            b - 0.5,
            color="black",
            lw=0.8,
            zorder=4,
        )

    ax.set_yticks((starts + bounds) / 2 - 0.5)

    ax.set_yticklabels([
        f"{block}\n({n} stations)"
        for block, n in zip(BLOCKS, counts)
    ])

    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_fontsize(7.5)

    # Calendar ticks: January and July
    ticks = [
        j for j, m in enumerate(months)
        if m.month in (1, 7)
    ]

    ax.set_xticks(ticks)

    ax.set_xticklabels(
        [months[j].strftime("%b %Y") for j in ticks],
        rotation=45,
        ha="right",
    )

    ax.tick_params(axis="x", labelsize=7.5, length=3)
    ax.tick_params(axis="y", length=0, pad=7)

    # January 2025 boundary
    if pd.Timestamp("2025-01-01") in midx:
        ax.axvline(
            midx[pd.Timestamp("2025-01-01")] - 0.5,
            color="#C0392B",
            ls="--",
            lw=1.2,
            zorder=5,
        )

    # Title and coverage subtitle
    ax.set_title(
        "Temporal Observational Sparsity Matrix "
        "(Salem District Groundwater Monitoring)\n"
        f"Overall Coverage: {coverage:.1f}% "
        f"({observed:,} Observed Out of {total:,} "
        "Station-Month Grid Cells)",
        fontsize=9,
        pad=30,
    )

    ax.set_xlabel(
        "Calendar Timeline (Monthly Grid, 2022–2025)",
        labelpad=7,
    )

    ax.set_ylabel(
        "Groundwater Monitoring Network (Stations Grouped by Block)",
        labelpad=8,
    )

    # Custom legend
    legend_elements = [
        Patch(
            facecolor="#244A73",
            edgecolor="black",
            label=f"Observed Month ({observed:,} rows, {coverage:.1f}%)",
        ),
        Patch(
            facecolor="#F1F3F5",
            edgecolor="#B0B0B0",
            label=f"Missing Month ({missing:,} rows, {100-coverage:.1f}%)",
        ),
        Patch(
            facecolor="white",
            edgecolor="#999999",
            hatch="////",
            label=f"No station sampled ({len(zero_months)} months)",
        ),
    ]

    ax.legend(
        handles=legend_elements,
        loc="lower left",
        bbox_to_anchor=(0, 1.01, 1, 0.12),
        mode="expand",
        ncol=2,
        fontsize=7,
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
        borderpad=0.5,
        handlelength=2.0,
        columnspacing=1.0,
    )

    # Axis borders
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("black")

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    save(fig, "Figure_04_sparsity")


fig_sparsity()
