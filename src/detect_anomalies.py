"""Detect anomalies with a simple z-score method on CSV data."""

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect metric anomalies via z-score.")
    parser.add_argument("--metric", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--only-anomalies", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    if args.metric not in df.columns:
        raise ValueError(f"Metric '{args.metric}' not in CSV columns")

    series = df[args.metric].astype(float)
    rolling_mean = series.rolling(args.window).mean()
    rolling_std = series.rolling(args.window).std(ddof=0)
    z_score = (series - rolling_mean) / rolling_std
    df["anomaly"] = (z_score.abs() > args.z_threshold).fillna(False)

    output_df = df[df["anomaly"]].copy() if args.only_anomalies else df
    output_path = args.output or str(Path(args.csv_path).with_suffix(".anomalies.csv"))
    output_df.to_csv(output_path, index=False)
    print(f"Anomalies detected: {df['anomaly'].sum()} out of {len(df)}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
