"""Load metric series from CSV and build supervised windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DatasetConfig:
    csv_path: str
    metric: str
    window: int = 30
    horizon: int = 5


def load_series(cfg: DatasetConfig) -> pd.Series:
    path = Path(cfg.csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {cfg.csv_path}")

    df = pd.read_csv(path)
    if cfg.metric not in df.columns:
        raise ValueError(f"Metric '{cfg.metric}' not in CSV columns")

    series = df[cfg.metric].astype(float).dropna().reset_index(drop=True)
    return series


def make_supervised(series: pd.Series | np.ndarray, window: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    values = series.values if hasattr(series, "values") else np.asarray(series)
    X, y = [], []
    for idx in range(len(values) - window - horizon + 1):
        X.append(values[idx : idx + window])
        y.append(values[idx + window : idx + window + horizon])
    return np.array(X), np.array(y)
