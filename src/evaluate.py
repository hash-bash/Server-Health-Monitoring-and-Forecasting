"""Evaluate models on a holdout split and report accuracy metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import DatasetConfig, load_series, make_supervised
from src.models.arima_model import forecast_arima, train_arima
from src.models.cnn_model import train_cnn
from src.models.gradient_boosting import train_gradient_boosting
from src.models.linear_regression import train_linear_regression
from src.models.lstm_model import train_lstm
from src.models.tft_model import train_tft
from src.preprocessing import apply_standardizer, build_tabular_features, compute_standardizer, inverse_standardizer


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    safe_true = np.where(y_true == 0, 1e-6, y_true)
    mape = float(np.mean(np.abs(errors / safe_true)) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def split_series(series: np.ndarray, test_size: int) -> tuple[np.ndarray, np.ndarray]:
    if test_size <= 0 or test_size >= len(series):
        raise ValueError("test_size must be > 0 and < length of series")
    return series[:-test_size], series[-test_size:]


def evaluate_linear(train: np.ndarray, test: np.ndarray, window: int) -> tuple[np.ndarray, dict]:
    horizon = len(test)
    scaler = compute_standardizer(train)
    train_scaled = apply_standardizer(train, scaler)
    X, y = make_supervised(train_scaled, window, horizon)
    X_features = build_tabular_features(X)
    model, _ = train_linear_regression(X_features, y)
    window_vals = apply_standardizer(train[-window:], scaler)
    X_window = build_tabular_features(window_vals)
    preds_scaled = model.predict(X_window).flatten()
    preds = inverse_standardizer(preds_scaled, scaler)
    return preds, compute_metrics(test, preds)


def evaluate_cnn(
    train: np.ndarray,
    test: np.ndarray,
    window: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    horizon = len(test)
    scaler = compute_standardizer(train)
    train_scaled = apply_standardizer(train, scaler)
    X, y = make_supervised(train_scaled, window, horizon)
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
    window_vals = apply_standardizer(train[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, 1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    preds = inverse_standardizer(preds_scaled, scaler)
    return preds, compute_metrics(test, preds)


def evaluate_gboost(train: np.ndarray, test: np.ndarray, window: int) -> tuple[np.ndarray, dict]:
    horizon = len(test)
    scaler = compute_standardizer(train)
    train_scaled = apply_standardizer(train, scaler)
    X, y = make_supervised(train_scaled, window, horizon)
    X_features = build_tabular_features(X)
    model, _ = train_gradient_boosting(X_features, y)
    window_vals = apply_standardizer(train[-window:], scaler)
    X_window = build_tabular_features(window_vals)
    preds_scaled = model.predict(X_window).flatten()
    preds = inverse_standardizer(preds_scaled, scaler)
    return preds, compute_metrics(test, preds)


def evaluate_arima(train: np.ndarray, test: np.ndarray, order: tuple[int, int, int]) -> tuple[np.ndarray, dict]:
    model = train_arima(train, order)
    preds = np.array(forecast_arima(model, len(test)))
    return preds, compute_metrics(test, preds)


def evaluate_lstm(
    train: np.ndarray,
    test: np.ndarray,
    window: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    horizon = len(test)
    scaler = compute_standardizer(train)
    train_scaled = apply_standardizer(train, scaler)
    X, y = make_supervised(train_scaled, window, horizon)
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    model, _ = train_lstm(
        X_tensor, y_tensor, horizon=horizon, epochs=epochs, batch_size=batch_size, verbose=False
    )
    window_vals = apply_standardizer(train[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    preds = inverse_standardizer(preds_scaled, scaler)
    return preds, compute_metrics(test, preds)


def evaluate_tft(
    train: np.ndarray,
    test: np.ndarray,
    window: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    horizon = len(test)
    scaler = compute_standardizer(train)
    train_scaled = apply_standardizer(train, scaler)
    X, y = make_supervised(train_scaled, window, horizon)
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
    window_vals = apply_standardizer(train[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        preds_scaled = model(window_tensor).numpy().flatten()
    preds = inverse_standardizer(preds_scaled, scaler)
    return preds, compute_metrics(test, preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on a holdout split.")
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--arima-order", type=str, default="2,1,2")
    parser.add_argument("--output", type=str, default="data/eval_results.json")
    args = parser.parse_args()

    cfg = DatasetConfig(csv_path=args.csv_path, metric=args.metric)
    series = load_series(cfg).values

    print(
        "Starting evaluation "
        f"(metric={args.metric} window={args.window} test_size={args.test_size})"
    )
    if len(series) < args.window + args.test_size + 1:
        raise ValueError("Not enough data for the requested window and test size")

    train, test = split_series(series, args.test_size)
    order = tuple(int(x) for x in args.arima_order.split(","))

    results = {}
    preds, metrics = evaluate_linear(train, test, args.window)
    results["linear"] = {"metrics": metrics, "predictions": preds.tolist()}

    preds, metrics = evaluate_gboost(train, test, args.window)
    results["gboost"] = {"metrics": metrics, "predictions": preds.tolist()}

    preds, metrics = evaluate_cnn(train, test, args.window, args.epochs, args.batch_size)
    results["cnn"] = {"metrics": metrics, "predictions": preds.tolist()}

    preds, metrics = evaluate_lstm(train, test, args.window, args.epochs, args.batch_size)
    results["lstm"] = {"metrics": metrics, "predictions": preds.tolist()}

    preds, metrics = evaluate_arima(train, test, order)
    results["arima"] = {"metrics": metrics, "predictions": preds.tolist()}

    preds, metrics = evaluate_tft(train, test, args.window, args.epochs, args.batch_size)
    results["tft"] = {"metrics": metrics, "predictions": preds.tolist()}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Model evaluation (lower is better):")
    for name, payload in results.items():
        m = payload["metrics"]
        print(f"- {name}: MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} MAPE={m['mape']:.2f}%")
    print(f"Saved to {output_path}")
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
