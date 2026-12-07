"""UCI Electrical Grid Stability Simulated Data."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Data_for_UCI_named.csv"
DOI = "10.24432/C5PG66"
URL = "https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data"


def load(path: Path | None = None):
    path = Path(path or DATA)
    df = pd.read_csv(path)
    # drop p1 (non-predictive: equals -sum consumers)
    feature_cols = [c for c in df.columns if c not in ("stab", "stabf", "p1")]
    X = df[feature_cols].to_numpy(dtype=float)
    # unstable is positive class
    y = (df["stabf"].astype(str).str.lower() == "unstable").to_numpy(dtype=int)
    return {
        "X": X,
        "y": y,
        "feature_names": feature_cols,
        "doi": DOI,
        "url": URL,
        "unstable_share": float(y.mean()),
    }
