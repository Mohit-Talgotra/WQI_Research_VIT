"""Figure 1: kernel density of the monthly WQI by block.

Reads src/data/monthly_wqi_parameter_dataset.csv (written by src/paper/preprocessing/monthly.py)
and saves figures/paper_numbered/Figure_01_wqi_density.png and .pdf.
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
    "Veerapandi": "#A5A5A5",
    "Yercaud": "#8064A2",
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


# Gaussian kernel density with Silverman's bandwidth.
def gaussian_kde_1d(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    h = 1.06 * x.std(ddof=1) * len(x) ** (-1 / 5)  # Silverman's rule of thumb
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(1) / (len(x) * h * np.sqrt(2 * np.pi))


# Figure 1: WQI density per block and for all blocks.
def fig_wqi_density():
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 4.2), sharex=True)
    grid = np.linspace(0, 150, 600)
    groups = [(b, MONTHLY[MONTHLY.Block == b]) for b in BLOCKS] + [("All five blocks", MONTHLY)]
    for i, (ax, (name, g)) in enumerate(zip(axes.flat, groups)):
        dens = gaussian_kde_1d(g.WQI_mean.values, grid)
        color = COLORS[name]

        ax.fill_between(grid, dens, color=color, alpha=0.22, lw=0)
        ax.plot(grid, dens, color=color, lw=1.3)
        ax.axvline(100, color="#444444", ls="--", lw=0.8)

        ax.set_xlim(0, 150)
        ax.set_ylabel("Density")
        ax.tick_params(labelbottom=True)
        panel_xlabel(ax, f"Water Quality Index\n{name} (n = {len(g)})", i)
    fig.tight_layout(h_pad=0.6)
    save(fig, "Figure_01_wqi_density")


fig_wqi_density()
