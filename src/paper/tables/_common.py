"""Shared helpers for the one-table-per-file scripts.

Each table_XX script reads result files written by the analysis scripts (run
`python run_all.py` once, or the script named in the table file), assembles the paper
table, prints it and saves it to reproducibility_results/paper_tables/table_XX_<name>.csv.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reproducibility_results" / "paper_tables"


def read(rel: str, made_by: str) -> pd.DataFrame:
    path = ROOT / rel
    if not path.exists():
        sys.exit(f"Missing {rel}. Run `python {made_by}` (or `python run_all.py`) first.")
    return pd.read_json(path, typ="series").to_frame().T if path.suffix == ".json" else pd.read_csv(path)


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format):
        print(df.to_string(index=False))
    print(f"\nSaved {path.relative_to(ROOT)}")
