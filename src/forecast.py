"""Run a single forecast and save results for downstream use."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import DatasetConfig, load_series
from src.models.arima_model import forecast_arima, load_arima
from src.models.cnn_model import load_cnn
from src.models.gradient_boosting import load_gradient_boosting
from src.models.linear_regression import load_linear
from src.models.lstm_model import load_lstm
from src.models.tft_model import load_tft
from src.preprocessing import (
    apply_standardizer,
    compute_standardizer,
    inverse_standardizer,
    select_tabular_features,
)
from src.utils import utc_now_iso


def estimate_threshold_crossing(
    forecast: np.ndarray, threshold: float, interval_seconds: int
) -> str:
    for idx, value in enumerate(forecast):
        if value >= threshold:
            minutes = (idx + 1) * interval_seconds / 60.0
            return f"Threshold {threshold} reached in ~{minutes:.2f} minutes"
    return f"Threshold {threshold} not reached in forecast horizon"


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast metrics.")
    parser.add_argument(
        "--model", choices=["linear", "arima", "cnn", "gboost", "lstm", "tft"], required=True
    )
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=80.0)
    parser.add_argument("--interval-seconds", type=int, default=5)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--output", type=str, default="data/forecast_results.json")
    args = parser.parse_args()

    cfg = DatasetConfig(
        csv_path=args.csv_path,
        metric=args.metric,
        window=args.window,
        horizon=args.horizon,
    )
    series = load_series(cfg)
    series_values = series.values

    forecast = None
    if args.model == "arima":
        model_path = args.model_path or f"models/arima_{args.metric}.pkl"
        model = load_arima(model_path)
        forecast = np.array(forecast_arima(model, args.horizon))

    elif args.model == "linear":
        model_path = args.model_path or f"models/linear_{args.metric}.joblib"
        model, scaler = load_linear(model_path)
        window = series_values[-args.window :]
        if scaler is None:
            X = select_tabular_features(model, window, args.window)
            forecast = model.predict(X).flatten()
        else:
            window_scaled = apply_standardizer(window, scaler)
            X = select_tabular_features(model, window_scaled, args.window)
            forecast_scaled = model.predict(X).flatten()
            forecast = inverse_standardizer(forecast_scaled, scaler)

    elif args.model == "gboost":
        model_path = args.model_path or f"models/gboost_{args.metric}.joblib"
        model, scaler = load_gradient_boosting(model_path)
        window = series_values[-args.window :]
        if scaler is None:
            X = select_tabular_features(model, window, args.window)
            forecast = model.predict(X).flatten()
        else:
            window_scaled = apply_standardizer(window, scaler)
            X = select_tabular_features(model, window_scaled, args.window)
            forecast_scaled = model.predict(X).flatten()
            forecast = inverse_standardizer(forecast_scaled, scaler)

    elif args.model == "lstm":
        model_path = args.model_path or f"models/lstm_{args.metric}.pt"
        model, scaler = load_lstm(model_path, args.horizon)
        window = series_values[-args.window :]
        if scaler is None:
            X = torch.tensor(window, dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                forecast = model(X).numpy().flatten()
        else:
            window_scaled = apply_standardizer(window, scaler)
            X = torch.tensor(window_scaled, dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                forecast_scaled = model(X).numpy().flatten()
            forecast = inverse_standardizer(forecast_scaled, scaler)

    elif args.model == "tft":
        model_path = args.model_path or f"models/tft_{args.metric}.pt"
        model, scaler = load_tft(model_path, args.window, args.horizon)
        window = series_values[-args.window :]
        if scaler is None:
            X = torch.tensor(window, dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                forecast = model(X).numpy().flatten()
        else:
            window_scaled = apply_standardizer(window, scaler)
            X = torch.tensor(window_scaled, dtype=torch.float32).view(1, -1)
            with torch.no_grad():
                forecast_scaled = model(X).numpy().flatten()
            forecast = inverse_standardizer(forecast_scaled, scaler)

    else:
        model_path = args.model_path or f"models/cnn_{args.metric}.pt"
        model, scaler = load_cnn(model_path, args.window, args.horizon)
        window = series_values[-args.window :]
        if scaler is None:
            X = torch.tensor(window, dtype=torch.float32).view(1, 1, -1)
            with torch.no_grad():
                forecast = model(X).numpy().flatten()
        else:
            window_scaled = apply_standardizer(window, scaler)
            X = torch.tensor(window_scaled, dtype=torch.float32).view(1, 1, -1)
            with torch.no_grad():
                forecast_scaled = model(X).numpy().flatten()
            forecast = inverse_standardizer(forecast_scaled, scaler)

    summary = estimate_threshold_crossing(forecast, args.threshold, args.interval_seconds)
    print(f"Forecast ({args.metric}): {forecast.tolist()}")
    print(summary)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": utc_now_iso(),
        "metric": args.metric,
        "model": args.model,
        "horizon": args.horizon,
        "interval_seconds": args.interval_seconds,
        "threshold": args.threshold,
        "summary": summary,
        "forecast": forecast.tolist(),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved forecast to {output_path}")


if __name__ == "__main__":
    main()
