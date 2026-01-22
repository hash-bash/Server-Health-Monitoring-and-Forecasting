"""Standardization and feature engineering utilities for time-series models."""

import numpy as np


def compute_standardizer(values: np.ndarray) -> dict:
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std == 0:
        std = 1.0
    return {"mean": mean, "std": std}


def apply_standardizer(values: np.ndarray, scaler: dict) -> np.ndarray:
    return (values - scaler["mean"]) / scaler["std"]


def inverse_standardizer(values: np.ndarray, scaler: dict) -> np.ndarray:
    return values * scaler["std"] + scaler["mean"]


def build_tabular_features(X: np.ndarray) -> np.ndarray:
    if X.ndim == 1:
        X_in = X.reshape(1, -1)
    else:
        X_in = X
    mean = np.mean(X_in, axis=1, keepdims=True)
    std = np.std(X_in, axis=1, keepdims=True)
    minv = np.min(X_in, axis=1, keepdims=True)
    maxv = np.max(X_in, axis=1, keepdims=True)
    last = X_in[:, -1:].copy()
    slope = (X_in[:, -1] - X_in[:, 0]).reshape(-1, 1)
    return np.concatenate([X_in, mean, std, minv, maxv, last, slope], axis=1)


def select_tabular_features(model: object, window_vals: np.ndarray, window: int) -> np.ndarray:
    base_n = getattr(model, "n_features_in_", None)
    if base_n is None and hasattr(model, "estimators_") and model.estimators_:
        base_n = getattr(model.estimators_[0], "n_features_in_", None)
    if base_n == window:
        return window_vals.reshape(1, -1)
    return build_tabular_features(window_vals)
