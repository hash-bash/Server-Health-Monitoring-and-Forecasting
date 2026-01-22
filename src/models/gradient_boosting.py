"""Gradient boosting model utilities for multi-output forecasting."""

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor


def train_gradient_boosting(X: np.ndarray, y: np.ndarray) -> tuple[MultiOutputRegressor, float]:
    X_flat = X.reshape(X.shape[0], -1)
    y_flat = y.reshape(y.shape[0], -1)
    base = GradientBoostingRegressor(random_state=42)
    model = MultiOutputRegressor(base)
    model.fit(X_flat, y_flat)
    preds = model.predict(X_flat)
    mae = float(mean_absolute_error(y_flat, preds))
    return model, mae


def save_gradient_boosting(model: MultiOutputRegressor, path: str, scaler: dict | None = None) -> None:
    payload = {"model": model, "scaler": scaler}
    joblib.dump(payload, path)


def load_gradient_boosting(path: str) -> tuple[MultiOutputRegressor, dict | None]:
    payload = joblib.load(path)
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"], payload.get("scaler")
    return payload, None
