"""Data loading utilities."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset into a DataFrame."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
    return pd.read_csv(dataset_path)


if __name__ == "__main__":
    from src.utils.config import DATASET_PATH

    dataframe = load_data(DATASET_PATH)
    print(dataframe.head())
