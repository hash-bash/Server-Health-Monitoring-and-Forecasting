"""Linear regression model utilities for multi-step forecasting."""

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def train_linear_regression(X: np.ndarray, y: np.ndarray) -> tuple[LinearRegression, float]:
    X_flat = X.reshape(X.shape[0], -1)
    y_flat = y.reshape(y.shape[0], -1)
    model = LinearRegression()
    model.fit(X_flat, y_flat)
    preds = model.predict(X_flat)
    mae = float(mean_absolute_error(y_flat, preds))
    return model, mae


def save_linear(model: LinearRegression, path: str, scaler: dict | None = None) -> None:
    payload = {"model": model, "scaler": scaler}
    joblib.dump(payload, path)


def load_linear(path: str) -> tuple[LinearRegression, dict | None]:
    payload = joblib.load(path)
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"], payload.get("scaler")
    return payload, None
