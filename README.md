# Server Health Monitoring and Forecasting

This repository contains a complete, local-first monitoring and forecasting workflow. It collects health signals from a machine, stores and visualizes the time series, and trains multiple forecasting models so you can anticipate capacity needs before resource limits are hit.

## Table of contents
- [Overview](#overview)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Features](#features)
- [Open-source stack](#open-source-stack)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Data and models](#data-and-models)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## Overview
The pipeline samples CPU, memory, disk, and network metrics on a schedule, exposes a Prometheus-compatible endpoint, and writes historical records into InfluxDB. Grafana dashboards display both live telemetry and historical trends, while forecasting models train on the CSV history to predict upcoming utilization and highlight potential anomalies. The project is designed to be a practical reference for building a metrics-to-forecast workflow on a single machine or small environment.

## Screenshots
Grafana dashboards shown below are sample views created from the included provisioning files. They illustrate a real-time overview of system health and a separate view focused on model forecasts.

![Grafana dashboard - metrics](screenshots/screenshot_1.png)
This screenshot shows live system health with CPU and memory panels on the top graphs.

![Grafana dashboard - forecasts](screenshots/screenshot_2.png)
This screenshot highlights forecasted utilization trends and threshold risk for capacity planning.

## Grafana dashboard
Dashboards are auto-provisioned when the Docker stack starts, so there is nothing to import manually.
```bash
docker compose up -d
```
Open `http://localhost:3000`, log in with `admin` / `admin`, and choose the `Server Health Forecasting` dashboard from the Grafana home page.

## Architecture
1. The collector samples local metrics and writes them to both CSV and InfluxDB for durable storage.
2. Prometheus scrapes the collector endpoint to make the metrics available for live dashboards and alerting.
3. Grafana renders the live time series and historical trends using the Prometheus and InfluxDB datasources.
4. Forecasting jobs train on the CSV history to generate predictions that support capacity planning and anomaly review.

## Features
- Real-time system metrics collection covering CPU, memory, disk, and network throughput for a practical health baseline.
- Prometheus-compatible `/metrics` endpoint so the collector can be scraped by standard monitoring tools.
- InfluxDB storage and Grafana dashboards for live views, trend inspection, and historical analysis.
- Forecasting models spanning classical and deep learning approaches: Linear Regression, Gradient Boosting, ARIMA, CNN, LSTM, TFT.
- Model comparison and evaluation reports to measure accuracy across different forecasting strategies.
- Basic anomaly detection to flag unusual spikes that deviate from expected patterns.

## Open-source stack
- Python for the end-to-end data pipeline, training scripts, and evaluation utilities.
- Prometheus for scraping metrics and providing a standard monitoring interface.
- Grafana for dashboarding and visualization of live and historical metrics.
- InfluxDB for time series persistence and query capabilities.
- Docker + Docker Compose to run the local stack with minimal setup.
- PyTorch for deep learning models such as CNN, LSTM, and TFT.
- scikit-learn for classical machine learning models like linear regression and gradient boosting.

## Getting started
### Prerequisites
- Docker Desktop to run InfluxDB, Prometheus, and Grafana locally.
- Python 3.10+ for the metric collector, model training, and forecasting scripts.

### Install dependencies
Create an isolated virtual environment and install the Python dependencies required by the collector and model training scripts.
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Start dashboards and storage
Bring up the monitoring stack in Docker so metrics and dashboards are ready before you collect data.
```bash
docker compose up -d
```

## Usage
### Collect metrics (CSV + InfluxDB)
Run the collector to generate a CSV history and write real-time values into InfluxDB for Grafana.
```bash
python -m src.collect_metrics --csv-path data/metrics.csv --interval-seconds 5 --duration-minutes 5
```

### Train models (examples)
Train individual forecasting models against a selected metric from the CSV history.
```bash
python -m src.train --model linear --metric cpu_percent --csv-path data/metrics.csv
python -m src.train --model gboost --metric cpu_percent --csv-path data/metrics.csv
python -m src.train --model arima --metric memory_percent --csv-path data/metrics.csv
python -m src.train --model cnn --metric cpu_percent --csv-path data/metrics.csv --epochs 30
python -m src.train --model lstm --metric cpu_percent --csv-path data/metrics.csv --epochs 30
python -m src.train --model tft --metric cpu_percent --csv-path data/metrics.csv --epochs 30
```

### Forecast and plan capacity
Generate a forecast and flag potential threshold breaches for capacity planning decisions.
```bash
python -m src.forecast --model cnn --metric cpu_percent --csv-path data/metrics.csv --threshold 80
```

### Detect anomalies
Scan the historical series for spikes that deviate from typical behavior.
```bash
python -m src.detect_anomalies --metric cpu_percent --csv-path data/metrics.csv
```

### Compare all models on one horizon
Produce side-by-side forecasts across all supported models for a consistent evaluation window.
```bash
python -m src.compare_forecasts --metric cpu_percent --csv-path data/metrics.csv --window 20 --horizon 10
```

## Makefile shortcuts
Run `make help` to list targets, then use the shortcuts below to avoid typing long commands.
```bash
make up
make venv
make install
make collect
make train-all
make forecast
make anomalies
make evaluate
make compare
make start-dashboard
make stop-dashboard
```

Override defaults with `VAR=value` to customize the data path, model metric, or training horizon without editing scripts.
```bash
make collect DURATION_MINUTES=10 CSV_PATH=data/metrics.csv
make train-cnn METRIC=memory_percent EPOCHS=50
make compare WINDOW=30 HORIZON=15
```

## Configuration
- Copy `.env.example` to `.env` to override InfluxDB URL, token, org, and bucket for your environment.
- Prometheus configuration lives in `config/prometheus/prometheus.yml` and controls the scrape target.
- Grafana provisioning files in `config/grafana/` define dashboards and datasources.

## Data and models
The CSV file at `data/metrics.csv` stores the historical record used for training and evaluation. Default columns include:
- `timestamp`
- `cpu_percent`
- `memory_percent`
- `memory_used_gb`
- `memory_total_gb`
- `disk_used_percent`
- `net_sent_mb`
- `net_recv_mb`
- `api_requests_per_minute` (optional)
- `api_error_rate` (optional)

Trained models are saved in `models/` when enabled, which makes it easy to reuse them for later forecasts.

## Troubleshooting
- InfluxDB write errors usually mean the `.env` settings do not match the values in `docker-compose.yml`.
- No Prometheus data typically indicates the collector is not running or the scrape port is misconfigured.
- Grafana login defaults to `admin` / `admin` at `http://localhost:3000` unless you have overridden it.

## Project structure
- `src/` Python pipeline for collection, training, forecasting, and evaluation logic.
- `config/` Grafana and Prometheus configuration files for dashboards and scraping.
- `screenshots/` Dashboard images for documentation and previews.
- `docker-compose.yml` Local stack definition for InfluxDB, Prometheus, and Grafana.

## Contributing
Issues and pull requests are welcome. Please describe your changes clearly and include any relevant logs, screenshots, or sample outputs to make review easier.

## License
No license file is included yet. Add a license if you plan to distribute this publicly or accept contributions.
