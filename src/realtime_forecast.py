"""Stream live forecasts and anomalies to InfluxDB for one or more metrics."""

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from influxdb_client import InfluxDBClient, Point, WriteOptions

from src.config import get_settings
from src.dataset import make_supervised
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


def write_forecasts(points: list[Point]) -> None:
    settings = get_settings()
    with InfluxDBClient(
        url=settings.influx_url,
        token=settings.influx_token,
        org=settings.influx_org,
    ) as client:
        write_api = client.write_api(write_options=WriteOptions(batch_size=1))
        write_api.write(bucket=settings.influx_bucket, record=points)


def compute_z_score(series: np.ndarray, window: int) -> tuple[float, float]:
    if len(series) < window:
        return 0.0, 0.0
    window_vals = series[-window:]
    mean = float(np.mean(window_vals))
    std = float(np.std(window_vals))
    current = float(series[-1])
    if std == 0:
        return 0.0, current
    return (current - mean) / std, current


def load_or_train_linear(
    series: np.ndarray, window: int, horizon: int, model_path: str | None
) -> tuple[np.ndarray, object, dict]:
    if model_path:
        model, scaler = load_linear(model_path)
        if scaler is None:
            window_vals = series[-window:]
            X_window = select_tabular_features(model, window_vals, window)
            preds = model.predict(X_window).flatten()
            return preds, model, None
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_features = build_tabular_features(X)
        model, _ = train_linear_regression(X_features, y)
    window_vals = apply_standardizer(series[-window:], scaler)
    X_window = build_tabular_features(window_vals)
    preds_scaled = model.predict(X_window).flatten()
    return inverse_standardizer(preds_scaled, scaler), model, scaler


def load_or_train_cnn(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, object, dict]:
    if model_path:
        model, scaler = load_cnn(model_path, window, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, 1, -1)
            with torch.no_grad():
                preds = model(window_tensor).numpy().flatten()
            return preds, model, None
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
        forecast_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(forecast_scaled, scaler), model, scaler


def load_or_train_gboost(
    series: np.ndarray, window: int, horizon: int, model_path: str | None
) -> tuple[np.ndarray, object, dict]:
    if model_path:
        model, scaler = load_gradient_boosting(model_path)
        if scaler is None:
            window_vals = series[-window:]
            X_window = select_tabular_features(model, window_vals, window)
            preds = model.predict(X_window).flatten()
            return preds, model, None
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_features = build_tabular_features(X)
        model, _ = train_gradient_boosting(X_features, y)
    window_vals = apply_standardizer(series[-window:], scaler)
    X_window = build_tabular_features(window_vals)
    preds_scaled = model.predict(X_window).flatten()
    return inverse_standardizer(preds_scaled, scaler), model, scaler


def load_or_train_lstm(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, object, dict]:
    if model_path:
        model, scaler = load_lstm(model_path, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                preds = model(window_tensor).numpy().flatten()
            return preds, model, None
    else:
        scaler = compute_standardizer(series)
        scaled_series = apply_standardizer(series, scaler)
        X, y = make_supervised(scaled_series, window, horizon)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        model, _ = train_lstm(
            X_tensor,
            y_tensor,
            horizon=horizon,
            epochs=epochs,
            batch_size=batch_size,
            verbose=False,
        )
    window_vals = apply_standardizer(series[-window:], scaler)
    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        forecast_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(forecast_scaled, scaler), model, scaler


def load_or_train_tft(
    series: np.ndarray,
    window: int,
    horizon: int,
    model_path: str | None,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, object, dict]:
    if model_path:
        model, scaler = load_tft(model_path, window, horizon)
        if scaler is None:
            window_tensor = torch.tensor(series[-window:], dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                preds = model(window_tensor).numpy().flatten()
            return preds, model, None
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
        forecast_scaled = model(window_tensor).numpy().flatten()
    return inverse_standardizer(forecast_scaled, scaler), model, scaler


def load_or_train_arima(
    series: np.ndarray, horizon: int, order: tuple[int, int, int], model_path: str | None
) -> tuple[np.ndarray, object]:
    if model_path:
        model = load_arima(model_path)
    else:
        model = train_arima(series, order)
    return np.array(forecast_arima(model, horizon)), model


def parse_metrics(metrics_arg: str | None, metric_arg: str | None) -> list[str]:
    if metrics_arg:
        return [metric.strip() for metric in metrics_arg.split(",") if metric.strip()]
    if metric_arg:
        return [metric_arg]
    raise ValueError("Provide --metric or --metrics.")


def load_series_map(csv_path: str, metrics: list[str]) -> dict[str, np.ndarray]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(path)
    series_map = {}
    for metric in metrics:
        if metric not in df.columns:
            raise ValueError(f"Metric '{metric}' not in CSV columns")
        series_map[metric] = df[metric].astype(float).dropna().to_numpy()
    return series_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Write live forecasts and anomalies to InfluxDB.")
    parser.add_argument("--metric", type=str, default=None)
    parser.add_argument("--metrics", type=str, default=None)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--interval-seconds", type=int, default=5)
    parser.add_argument("--z-window", type=int, default=30)
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--arima-order", type=str, default="2,1,2")
    parser.add_argument("--linear-model", type=str, default=None)
    parser.add_argument("--gboost-model", type=str, default=None)
    parser.add_argument("--cnn-model", type=str, default=None)
    parser.add_argument("--lstm-model", type=str, default=None)
    parser.add_argument("--arima-model", type=str, default=None)
    parser.add_argument("--tft-model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    metrics = parse_metrics(args.metrics, args.metric)
    order = tuple(int(x) for x in args.arima_order.split(","))
    series_len: dict[str, int] = {metric: 0 for metric in metrics}
    linear_model: dict[str, object | None] = {metric: None for metric in metrics}
    gboost_model: dict[str, object | None] = {metric: None for metric in metrics}
    cnn_model: dict[str, object | None] = {metric: None for metric in metrics}
    lstm_model: dict[str, object | None] = {metric: None for metric in metrics}
    arima_model: dict[str, object | None] = {metric: None for metric in metrics}
    tft_model: dict[str, object | None] = {metric: None for metric in metrics}
    scaler_map: dict[str, dict | None] = {metric: None for metric in metrics}

    while True:
        series_map = load_series_map(args.csv_path, metrics)
        points: list[Point] = []
        now = datetime.now(timezone.utc)

        for metric in metrics:
            series = series_map[metric]
            if len(series) < args.window + args.horizon + 1:
                continue

            retrain_now = args.retrain or series_len[metric] != len(series)
            series_len[metric] = len(series)

            if retrain_now or linear_model[metric] is None:
                linear_forecast, linear_model[metric], scaler_map[metric] = load_or_train_linear(
                    series, args.window, args.horizon, args.linear_model
                )
            else:
                scaler = scaler_map[metric]
                if scaler is None:
                    window_vals = series[-args.window:]
                    X_window = select_tabular_features(linear_model[metric], window_vals, args.window)
                    linear_forecast = linear_model[metric].predict(X_window).flatten()
                else:
                    window_vals = apply_standardizer(series[-args.window:], scaler)
                    X_window = build_tabular_features(window_vals)
                    linear_forecast = linear_model[metric].predict(X_window).flatten()
                    linear_forecast = inverse_standardizer(linear_forecast, scaler)

            if retrain_now or gboost_model[metric] is None:
                gboost_forecast, gboost_model[metric], scaler_map[metric] = load_or_train_gboost(
                    series, args.window, args.horizon, args.gboost_model
                )
            else:
                scaler = scaler_map[metric]
                if scaler is None:
                    window_vals = series[-args.window:]
                    X_window = select_tabular_features(gboost_model[metric], window_vals, args.window)
                    gboost_forecast = gboost_model[metric].predict(X_window).flatten()
                else:
                    window_vals = apply_standardizer(series[-args.window:], scaler)
                    X_window = build_tabular_features(window_vals)
                    gboost_forecast = gboost_model[metric].predict(X_window).flatten()
                    gboost_forecast = inverse_standardizer(gboost_forecast, scaler)

            if retrain_now or cnn_model[metric] is None:
                cnn_forecast, cnn_model[metric], scaler_map[metric] = load_or_train_cnn(
                    series, args.window, args.horizon, args.cnn_model, args.epochs, args.batch_size
                )
            else:
                scaler = scaler_map[metric]
                if scaler is None:
                    window_tensor = torch.tensor(series[-args.window:], dtype=torch.float32).view(1, 1, -1)
                    with torch.no_grad():
                        cnn_forecast = cnn_model[metric](window_tensor).numpy().flatten()
                else:
                    window_vals = apply_standardizer(series[-args.window:], scaler)
                    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, 1, -1)
                    with torch.no_grad():
                        cnn_scaled = cnn_model[metric](window_tensor).numpy().flatten()
                    cnn_forecast = inverse_standardizer(cnn_scaled, scaler)

            if retrain_now or lstm_model[metric] is None:
                lstm_forecast, lstm_model[metric], scaler_map[metric] = load_or_train_lstm(
                    series,
                    args.window,
                    args.horizon,
                    args.lstm_model,
                    args.epochs,
                    args.batch_size,
                )
            else:
                scaler = scaler_map[metric]
                if scaler is None:
                    window_tensor = torch.tensor(series[-args.window:], dtype=torch.float32).view(1, -1)
                    with torch.no_grad():
                        lstm_forecast = lstm_model[metric](window_tensor).numpy().flatten()
                else:
                    window_vals = apply_standardizer(series[-args.window:], scaler)
                    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
                    with torch.no_grad():
                        lstm_scaled = lstm_model[metric](window_tensor).numpy().flatten()
                    lstm_forecast = inverse_standardizer(lstm_scaled, scaler)

            if retrain_now or arima_model[metric] is None:
                arima_forecast, arima_model[metric] = load_or_train_arima(
                    series, args.horizon, order, args.arima_model
                )
            else:
                arima_forecast = np.array(forecast_arima(arima_model[metric], args.horizon))

            if retrain_now or tft_model[metric] is None:
                tft_forecast, tft_model[metric], scaler_map[metric] = load_or_train_tft(
                    series,
                    args.window,
                    args.horizon,
                    args.tft_model,
                    args.epochs,
                    args.batch_size,
                )
            else:
                scaler = scaler_map[metric]
                if scaler is None:
                    window_tensor = torch.tensor(series[-args.window:], dtype=torch.float32).view(1, -1)
                    with torch.no_grad():
                        tft_forecast = tft_model[metric](window_tensor).numpy().flatten()
                else:
                    window_vals = apply_standardizer(series[-args.window:], scaler)
                    window_tensor = torch.tensor(window_vals, dtype=torch.float32).view(1, -1)
                    with torch.no_grad():
                        tft_scaled = tft_model[metric](window_tensor).numpy().flatten()
                    tft_forecast = inverse_standardizer(tft_scaled, scaler)

            z_score, current = compute_z_score(series, args.z_window)
            anomaly_flag = 1.0 if abs(z_score) >= args.z_threshold else 0.0

            for idx in range(args.horizon):
                forecast_time = now + timedelta(seconds=args.interval_seconds * (idx + 1))
                point = (
                    Point("pc_forecast")
                    .tag("metric", metric)
                    .field("linear_forecast", float(linear_forecast[idx]))
                    .field("gboost_forecast", float(gboost_forecast[idx]))
                    .field("cnn_forecast", float(cnn_forecast[idx]))
                    .field("lstm_forecast", float(lstm_forecast[idx]))
                    .field("arima_forecast", float(arima_forecast[idx]))
                    .field("tft_forecast", float(tft_forecast[idx]))
                    .time(forecast_time)
                )
                points.append(point)

            anomaly_point = (
                Point("pc_anomaly")
                .tag("metric", metric)
                .field("anomaly_flag", anomaly_flag)
                .field("anomaly_score", float(z_score))
                .field("current_value", float(current))
                .time(now)
            )
            points.append(anomaly_point)

        if points:
            try:
                write_forecasts(points)
            except Exception as exc:
                print(f"InfluxDB write failed: {exc}")

        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
