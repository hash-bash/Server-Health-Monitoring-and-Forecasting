# Server Health Monitoring and Metrics Forecasting

This project collects local PC health metrics, ships them to InfluxDB, exposes them to Prometheus, and trains multiple forecasting models (Linear Regression, Gradient Boosting, ARIMA, CNN, LSTM, TFT) for trend prediction and resource planning.

## What you get
- Real-time metrics collection: CPU, memory, disk usage, network I/O, and optional API metrics.
- Storage and dashboards: InfluxDB + Grafana, Prometheus scrape endpoint.
- Forecasting models: Linear Regression, Gradient Boosting, ARIMA, CNN, LSTM, TFT (PyTorch) with comparative evaluation.
- Anomaly detection: simple z-score detector to flag spikes.

## Architecture overview
1) `collect_metrics.py` samples metrics and writes to CSV and InfluxDB.
2) Prometheus scrapes the collector for real-time dashboards.
3) Grafana visualizes live metrics and historical trends.
4) Forecasting models train on CSV data for capacity planning.

## Metrics schema
CSV columns in `data/metrics.csv`:
- `timestamp` ISO-8601 UTC timestamp
- `cpu_percent` CPU utilization %
- `memory_percent` RAM utilization %
- `memory_used_gb` RAM used (GB)
- `memory_total_gb` RAM total (GB)
- `disk_used_percent` Disk usage %
- `net_sent_mb` Network sent (MB)
- `net_recv_mb` Network received (MB)
- `api_requests_per_minute` Optional API load signal
- `api_error_rate` Optional API error rate

## Quick start (WSL/Linux)
1) Start the storage and dashboards
```
docker compose up -d
```

2) Install Python dependencies
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3) Collect metrics
```
python3 -m src.collect_metrics --csv-path data/metrics.csv --interval-seconds 5 --duration-minutes 5
```

4) Train models (examples)
```
python -m src.train --model linear --metric cpu_percent --csv-path data/metrics.csv
python -m src.train --model gboost --metric cpu_percent --csv-path data/metrics.csv
python -m src.train --model arima --metric memory_percent --csv-path data/metrics.csv
python -m src.train --model cnn --metric cpu_percent --csv-path data/metrics.csv --epochs 30
python -m src.train --model lstm --metric cpu_percent --csv-path data/metrics.csv --epochs 30
python -m src.train --model tft --metric cpu_percent --csv-path data/metrics.csv --epochs 30
```

5) Forecast and plan capacity
```
python -m src.forecast --model cnn --metric cpu_percent --csv-path data/metrics.csv --threshold 80
```

6) Detect anomalies
```
python -m src.detect_anomalies --metric cpu_percent --csv-path data/metrics.csv
```

## Evaluate model performance
Run an automated comparison on a holdout window:
```
python -m src.evaluate --metric cpu_percent --csv-path data/metrics.csv --test-size 10 --window 20
```
This produces a quick MAE/RMSE/MAPE report and saves results to `data/evaluation_results.json`.

## Compare all six forecasts at once
Generate side-by-side forecasts (linear, gradient boosting, CNN, LSTM, ARIMA, TFT) for the same horizon:
```
python -m src.compare_forecasts --metric cpu_percent --csv-path data/metrics.csv --window 20 --horizon 10
```
If you already trained models and want to reuse them:
```
python -m src.compare_forecasts --metric cpu_percent --csv-path data/metrics.csv --window 20 --horizon 10 ^
  --linear-model models/linear_cpu_percent.joblib --gboost-model models/gboost_cpu_percent.joblib ^
  --cnn-model models/cnn_cpu_percent.pt --lstm-model models/lstm_cpu_percent.pt ^
  --arima-model models/arima_cpu_percent.pkl --tft-model models/tft_cpu_percent.pt
```

## Run the full stack
1) Start metrics collection (keep this running)
```
python -m src.collect_metrics --interval-seconds 5 --csv-path data/metrics.csv --duration-minutes 30
```

2) Open Grafana
- URL: `http://localhost:3000`
- Login: `admin` / `admin`

3) Train and forecast after collecting data
```
python -m src.train --model cnn --metric cpu_percent --csv-path data/metrics.csv --epochs 30
python -m src.forecast --model cnn --metric cpu_percent --csv-path data/metrics.csv --threshold 80
```

## Live dashboard with 6-model forecasts + spike detection
This writes live forecasts and anomalies for CPU and memory into InfluxDB for Grafana to visualize.
```
python -m src.realtime_forecast --metrics cpu_percent,memory_percent --csv-path data/metrics.csv --window 20 --horizon 90 --interval-seconds 10
```
Grafana dashboard: `Server Health Forecasting` (auto-provisioned).

## Makefile shortcuts
Common tasks are wrapped in the Makefile (override defaults with `VAR=value`):
```
make train-all
make evaluate
make compare
make start-dashboard
make stop-dashboard
```

## Stop services
```
docker compose down
```

## Capacity planning example
Use the forecast to decide when to scale:
```
python -m src.forecast --model cnn --metric cpu_percent --csv-path data/metrics.csv --threshold 80
```
If the forecast predicts CPU >= 80%, consider scaling resources or reducing load.

## Troubleshooting
- If InfluxDB writes fail, make sure `docker compose up -d` is running and `.env` matches the token/org/bucket in `docker-compose.yml`.
- If Prometheus shows no data, ensure `collect_metrics.py` is running and `PROMETHEUS_PORT` matches `config/prometheus/prometheus.yml`.

## Extend the project
- Add new metrics: update `METRIC_COLUMNS` in `src/collect_metrics.py` and retrain.
- Add new models: implement in `src/models/` and add to `src/train.py` + `src/evaluate.py`.
- Add alerts: build Grafana alert rules on predicted threshold crossings.

## Notes
- Prometheus scrapes `http://host.docker.internal:8000/metrics` by default.
- Grafana runs on `http://localhost:3000` (admin/admin) and is pre-configured for InfluxDB + Prometheus.
- Grafana dashboards are auto-provisioned from `config/grafana/dashboards/`.
- API metrics are optional. Pass a JSON file with `requests_per_minute` and `error_rate` fields to the collector.

## Project layout
- `src/collect_metrics.py` local metrics collector + Prometheus endpoint
- `src/train.py` train forecasting models
- `src/forecast.py` forecast and capacity planning
- `config/` Grafana + Prometheus configuration
- `data/` local CSV metrics data (generated)

## Environment variables
Copy `.env.example` to `.env` if you want to change defaults like InfluxDB URL, token, org, and bucket.
