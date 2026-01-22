"""CLI entry point to train forecasting models and save artifacts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.dataset import DatasetConfig, load_series, make_supervised
from src.models.arima_model import save_arima, train_arima
from src.models.cnn_model import save_cnn, train_cnn
from src.models.gradient_boosting import save_gradient_boosting, train_gradient_boosting
from src.models.linear_regression import save_linear, train_linear_regression
from src.models.lstm_model import save_lstm, train_lstm
from src.models.tft_model import save_tft, train_tft
from src.preprocessing import apply_standardizer, build_tabular_features, compute_standardizer, inverse_standardizer


def summarize_torch_model(model: torch.nn.Module) -> str:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"{model.__class__.__name__} params={total_params} trainable={trainable_params}"


def mae_original(preds_scaled: np.ndarray, y_scaled: np.ndarray, scaler: dict) -> float:
    preds = inverse_standardizer(preds_scaled, scaler)
    y_true = inverse_standardizer(y_scaled, scaler)
    return float(np.mean(np.abs(preds - y_true)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train forecasting models.")
    parser.add_argument(
        "--model", choices=["linear", "arima", "cnn", "gboost", "lstm", "tft"], required=True
    )
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--arima-order", type=str, default="2,1,2")
    parser.add_argument("--output-dir", type=str, default="models")
    args = parser.parse_args()

    cfg = DatasetConfig(
        csv_path=args.csv_path,
        metric=args.metric,
        window=args.window,
        horizon=args.horizon,
    )
    series = load_series(cfg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series_values = series.values
    if args.model == "arima":
        order = tuple(int(x) for x in args.arima_order.split(","))
        print("Training ARIMA...")
        model = train_arima(series_values, order)
        output_path = output_dir / f"arima_{args.metric}.pkl"
        save_arima(model, str(output_path))
        print(f"Saved ARIMA model to {output_path}")
        print(f"Model details: ARIMA order={order} aic={getattr(model, 'aic', 'n/a')}")
        return

    scaler = compute_standardizer(series_values)
    scaled_series = apply_standardizer(series_values, scaler)
    X, y = make_supervised(scaled_series, args.window, args.horizon)

    if args.model == "linear":
        print("Training Linear Regression...")
        X_features = build_tabular_features(X)
        model, _ = train_linear_regression(X_features, y)
        preds_scaled = model.predict(X_features)
        mae = mae_original(preds_scaled, y, scaler)
        output_path = output_dir / f"linear_{args.metric}.joblib"
        save_linear(model, str(output_path), scaler=scaler)
        print(f"MAE: {mae:.4f}")
        print(f"Saved Linear Regression model to {output_path}")
        print(f"Model details: LinearRegression n_features_in_={model.n_features_in_}")
        return

    if args.model == "gboost":
        print("Training Gradient Boosting...")
        X_features = build_tabular_features(X)
        model, _ = train_gradient_boosting(X_features, y)
        preds_scaled = model.predict(X_features)
        mae = mae_original(preds_scaled, y, scaler)
        output_path = output_dir / f"gboost_{args.metric}.joblib"
        save_gradient_boosting(model, str(output_path), scaler=scaler)
        print(f"MAE: {mae:.4f}")
        print(f"Saved Gradient Boosting model to {output_path}")
        base = model.estimator
        trees = getattr(base, "n_estimators", "n/a")
        if hasattr(model, "estimators_") and model.estimators_:
            trees = getattr(model.estimators_[0], "n_estimators", trees)
        print(f"Model details: GradientBoosting trees={trees} learning_rate={base.learning_rate}")
        return

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    if args.model == "lstm":
        print("Training LSTM...")
        model, _ = train_lstm(
            X_tensor,
            y_tensor,
            horizon=args.horizon,
            epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=True,
        )
        with torch.no_grad():
            preds_scaled = model(X_tensor).numpy()
        mae = mae_original(preds_scaled, y, scaler)
        output_path = output_dir / f"lstm_{args.metric}.pt"
        save_lstm(model, str(output_path), scaler=scaler)
        print(f"MAE: {mae:.4f}")
        print(f"Saved LSTM model to {output_path}")
        print(f"Model details: {summarize_torch_model(model)}")
        return

    if args.model == "tft":
        print("Training TFT...")
        model, _ = train_tft(
            X_tensor,
            y_tensor,
            window=args.window,
            horizon=args.horizon,
            epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=True,
        )
        with torch.no_grad():
            preds_scaled = model(X_tensor).numpy()
        mae = mae_original(preds_scaled, y, scaler)
        output_path = output_dir / f"tft_{args.metric}.pt"
        save_tft(model, str(output_path), scaler=scaler)
        print(f"MAE: {mae:.4f}")
        print(f"Saved TFT model to {output_path}")
        print(f"Model details: {summarize_torch_model(model)}")
        return

    X_tensor = X_tensor.unsqueeze(1)
    print("Training CNN...")
    model, _ = train_cnn(
        X_tensor,
        y_tensor,
        window=args.window,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=True,
    )
    with torch.no_grad():
        preds_scaled = model(X_tensor).numpy()
    mae = mae_original(preds_scaled, y, scaler)
    output_path = output_dir / f"cnn_{args.metric}.pt"
    save_cnn(model, str(output_path), scaler=scaler)
    print(f"MAE: {mae:.4f}")
    print(f"Saved CNN model to {output_path}")
    print(f"Model details: {summarize_torch_model(model)}")


if __name__ == "__main__":
    main()
