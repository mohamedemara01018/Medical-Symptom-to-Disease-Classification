"""Optional Kaggle API download helper for the Symptom2Disease dataset."""

from __future__ import annotations

import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_SLUG = "niyarrbarman/symptom2disease"


def download_dataset() -> None:
    """Download and unzip the dataset using the Kaggle CLI."""
    DATA_DIR.mkdir(exist_ok=True)
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            DATASET_SLUG,
            "-p",
            str(DATA_DIR),
            "--unzip",
        ],
        check=True,
    )


if __name__ == "__main__":
    download_dataset()
