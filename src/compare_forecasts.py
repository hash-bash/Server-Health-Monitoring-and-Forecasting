"""CLI to compare multi-model forecasts for a single metric."""

import argparse

import numpy as np
import torch

from src.dataset import DatasetConfig, load_series, make_supervised
from src.models.arima_model import forecast_arima, load_arima, train_arima
from src.models.cnn_model import load_cnn, train_cnn
from src.models.gradient_boosting import load_gradient_boosting, train_gradient_boosting
from src.models.linear_regression import load_linear, train_linear_regression
from src.models.lstm_model import load_lstm, train_lstm
from src.models.tft_model import load_tft, train_tft
from src.preprocessing import (
    apply_standardizer,
    build_tabular_features,
    compute_standardizer,
    inverse_standardizer,
    select_tabular_features,
)


def load_or_train_linear(series: np.ndarray, window: int, horizon: int, model_path: str | None) -> np.ndarray:
    if model_path:
        model, scaler = load_linear(model_path)
        if scaler is None:
            window_vals = series[-window:]
            X_window = select_tabular_features(model, window_vals, window)
            return model.predict(X_window).flatten()
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_features = build_tabular_features(X)
        model, _ = train_linear_regression(X_features, y)
    window_vals = apply_standardizer(series[-window:], scaler)
    X_window = select_tabular_features(model, window_vals, window)
    preds_scaled = model.predict(X_window).flatten()
    return inverse_standardizer(preds_scaled, scaler)


def load_or_train_cnn(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    if model_path:
        model, scaler = load_cnn(model_path, window, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, 1, -1)
            with torch.no_grad():
                return model(window_tensor).numpy().flatten()
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        model, _ = train_cnn(
            X_tensor,
            y_tensor,
            window=window,
            horizon=horizon,
            epochs=epochs,
            batch_size=batch_size,
            verbose=False,
        )
    window_vals = apply_standardizer(series[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(preds_scaled, scaler)


def load_or_train_gboost(
    series: np.ndarray, window: int, horizon: int, model_path: str | None
) -> np.ndarray:
    if model_path:
        model, scaler = load_gradient_boosting(model_path)
        if scaler is None:
            window_vals = series[-window:]
            X_window = select_tabular_features(model, window_vals, window)
            return model.predict(X_window).flatten()
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_features = build_tabular_features(X)
        model, _ = train_gradient_boosting(X_features, y)
    window_vals = apply_standardizer(series[-window:], scaler)
    X_window = select_tabular_features(model, window_vals, window)
    preds_scaled = model.predict(X_window).flatten()
    return inverse_standardizer(preds_scaled, scaler)


def load_or_train_arima(
    series: np.ndarray, horizon: int, order: tuple[int, int, int], model_path: str | None
) -> np.ndarray:
    if model_path:
        model = load_arima(model_path)
    else:
        model = train_arima(series, order)
    return np.array(forecast_arima(model, horizon))


def load_or_train_lstm(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    if model_path:
        model, scaler = load_lstm(model_path, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                return model(window_tensor).numpy().flatten()
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        model, _ = train_lstm(
            X_tensor, y_tensor, horizon=horizon, epochs=epochs, batch_size=batch_size, verbose=False
        )
    window_vals = apply_standardizer(series[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(preds_scaled, scaler)


def load_or_train_tft(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> np.ndarray:
    if model_path:
        model, scaler = load_tft(model_path, window, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                return model(window_tensor).numpy().flatten()
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        model, _ = train_tft(
            X_tensor,
            y_tensor,
            window=window,
            horizon=horizon,
            epochs=epochs,
            batch_size=batch_size,
            verbose=False,
        )
    window_vals = apply_standardizer(series[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(preds_scaled, scaler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare forecasts from all six models.")
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--arima-order", type=str, default="2,1,2")
    parser.add_argument("--linear-model", type=str, default=None)
    parser.add_argument("--cnn-model", type=str, default=None)
    parser.add_argument("--arima-model", type=str, default=None)
    parser.add_argument("--gboost-model", type=str, default=None)
    parser.add_argument("--lstm-model", type=str, default=None)
    parser.add_argument("--tft-model", type=str, default=None)
    args = parser.parse_args()

    cfg = DatasetConfig(
        csv_path=args.csv_path,
        metric=args.metric,
        window=args.window,
        horizon=args.horizon,
    )
    series = load_series(cfg).values

    print(
        "Starting forecast comparison "
        f"(metric={args.metric} window={args.window} horizon={args.horizon})"
    )
    if len(series) < args.window + args.horizon + 1:
        raise ValueError("Not enough data for the requested window and horizon")

    order = tuple(int(x) for x in args.arima_order.split(","))

    linear_forecast = load_or_train_linear(series, args.window, args.horizon, args.linear_model)
    cnn_forecast = load_or_train_cnn(
        series, args.window, args.horizon, args.cnn_model, args.epochs, args.batch_size
    )
    arima_forecast = load_or_train_arima(series, args.horizon, order, args.arima_model)
    gboost_forecast = load_or_train_gboost(series, args.window, args.horizon, args.gboost_model)
    lstm_forecast = load_or_train_lstm(
        series, args.window, args.horizon, args.lstm_model, args.epochs, args.batch_size
    )
    tft_forecast = load_or_train_tft(
        series, args.window, args.horizon, args.tft_model, args.epochs, args.batch_size
    )

    print("Forecast comparison:")
    for idx in range(args.horizon):
        print(
            f"t+{idx+1}: linear={linear_forecast[idx]:.3f} "
            f"gboost={gboost_forecast[idx]:.3f} cnn={cnn_forecast[idx]:.3f} "
            f"lstm={lstm_forecast[idx]:.3f} arima={arima_forecast[idx]:.3f} "
            f"tft={tft_forecast[idx]:.3f}"
        )
    print("Forecast comparison complete.")


if __name__ == "__main__":
    main()
