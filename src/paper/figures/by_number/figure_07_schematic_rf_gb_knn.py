"""Schematics of Random Forest, Gradient Boosting and K-Nearest Neighbours (paper Figure 7)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figures" / "paper_numbered"
name = "Figure_07_model_schematics"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 7,
})

W, H = 940, 357          # drawing coordinates, origin at top left
WIDTH_IN = 6.2           # width of the figure in the manuscript
fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, size=7):
    ax.text(x, y, s, ha="center", va="center", fontsize=size, linespacing=1.1)


def box(x, y, w, h, s, fill="white", size=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc=fill, ec="black", lw=0.8,
                                boxstyle="round,pad=0,rounding_size=4"))
    text(x, y, s, size)


def arrow(start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8,
                                shrinkA=0, shrinkB=0, mutation_scale=7))


def dot(x, y, filled=False, size=3):
    ax.plot(x, y, "o", ms=size, mec="black", mew=0.7, mfc="black" if filled else "white", zorder=3)


def tree(x, y):
    """Small binary tree with its root at (x, y)."""
    for side in (-1, 1):
        cx, cy = x + 13 * side, y + 18
        ax.plot([x, cx], [y, cy], color="black", lw=0.7)
        for leaf in (-5, 6):
            ax.plot([cx, cx + leaf], [cy, cy + 17], color="black", lw=0.7)
            dot(cx + leaf, cy + 17)
        dot(cx, cy)
    dot(x, y)


# (A) Random Forest
box(154, 26, 187, 34, "Training data", "#efefef", 7.5)
for x in (54, 154, 255):
    arrow((154, 43), (x, 73))
    box(x, 88, 86, 31, "Bootstrap\nsample", size=6.8)
    arrow((x, 103), (x, 121))
    tree(x, 133)
    arrow((x, 174), (154, 219))
box(154, 236, 156, 34, "Average of trees", size=7.5)

# (B) Gradient Boosting
box(466, 26, 187, 34, "Training data", "#efefef", 7.5)
arrow((466, 43), (391, 73))
labels = ["Tree 1 fits\nthe target", "Tree 2 fits the\nremaining error", "Tree M fits the\nremaining error"]
for y, label in zip((75, 143, 211), labels):
    tree(391, y)
    text(503, y + 16, label, 6.5)
for y in (112, 180):
    arrow((391, y), (391, y + 26))
text(469, 273, "Prediction = sum of scaled trees", 6.5)

# (C) K-Nearest Neighbours
query = (785, 150)
ax.add_patch(Circle(query, 66, fill=False, ec="black", lw=0.7, ls="--"))
for point, lw in [((780, 137), 2.0), ((811, 147), 1.7), ((778, 213), 1.0)]:  # nearer = thicker
    ax.plot(*zip(query, point), color="black", lw=lw)
    dot(*point, filled=True, size=4)
ax.plot(*query, "*", ms=8, mec="black", mew=0.6, mfc="#808080", zorder=4)
others = [(656, 71), (721, 56), (729, 58), (770, 47), (781, 64), (809, 29), (810, 52), (902, 78),
          (664, 147), (718, 164), (853, 158), (730, 205), (658, 227), (708, 235), (826, 225),
          (847, 219), (861, 236), (807, 264), (747, 274)]
for point in others:
    dot(*point)

# Panel captions
for x, label in [(154, "Random Forest\n(A)"), (466, "Gradient Boosting\n(B)"),
                 (779, "K-Nearest Neighbours, k = 3,\nweights proportional to inverse distance\n(C)")]:
    ax.text(x, 302, label, ha="center", va="top", fontsize=7.5, linespacing=1.1)

# No bbox="tight": the saved width stays exactly WIDTH_IN
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"{name}.png", dpi=300)
fig.savefig(OUT / f"{name}.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(OUT / f"{name}.pdf")
plt.close(fig)
print("saved", (OUT / name).relative_to(ROOT))