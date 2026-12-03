"""Shared helper for the one-figure-per-file scripts.

Each figure_XX script draws one paper figure with the same function the all-in-one
`generate_paper_figures.py` uses (so the two always agree), then copies it to
figures/paper_numbered/Figure_XX_<name>.png and .pdf. The figures read result files
written by the analysis scripts: run `python run_all.py` once first.
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "figures" / "paper_numbered"


def publish(source: Path, name: str) -> None:
    """Copy a drawn figure (png, and pdf when present) to its paper-numbered name."""
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        src = source.with_suffix(ext)
        if src.exists():
            shutil.copyfile(src, OUT / f"{name}{ext}")
    print(f"Saved figures/paper_numbered/{name}.png")


def draw(function_name: str, source_name: str, name: str, *args) -> None:
    from src.paper.figures import generate_paper_figures as g
    getattr(g, function_name)(*args)
    publish(g.OUT / source_name, name)
