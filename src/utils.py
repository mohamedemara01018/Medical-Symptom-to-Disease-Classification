"""Shared project utilities for the symptom-to-disease classifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Symptom2Disease.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the dataset and normalize column names.

    The CSV has an unnamed first column from the source export. It is removed
    here so the rest of the project only works with ``label`` and ``text``.
    """
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed|^H1$|^$", regex=True)]
    expected = {"label", "text"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df[["label", "text"]].dropna().reset_index(drop=True)


def ensure_project_dirs() -> None:
    """Create output directories used by training and evaluation."""
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
