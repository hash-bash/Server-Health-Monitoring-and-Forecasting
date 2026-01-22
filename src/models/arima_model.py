"""ARIMA model utilities for classic statistical forecasting."""

import warnings

import joblib
import numpy as np
from statsmodels.tsa.arima.model import ARIMA


def train_arima(series: np.ndarray, order: tuple[int, int, int]) -> object:
    model = ARIMA(series, order=order)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Non-invertible starting MA parameters found",
            category=UserWarning,
        )
        return model.fit()


def forecast_arima(model: object, steps: int) -> np.ndarray:
    return model.forecast(steps=steps)


def save_arima(model: object, path: str) -> None:
    joblib.dump(model, path)


def load_arima(path: str) -> object:
    return joblib.load(path)
