.PHONY: help up down venv install collect train-linear train-gboost train-arima \
	train-cnn train-lstm train-tft train-all forecast anomalies evaluate \
	compare start-dashboard stop-dashboard

# Core defaults (override with VAR=value when invoking make).
PYTHON ?= python3
CSV_PATH ?= data/metrics.csv
METRIC ?= cpu_percent
WINDOW ?= 20
HORIZON ?= 10
EPOCHS ?= 30
TEST_SIZE ?= 10
THRESHOLD ?= 80
DURATION_MINUTES ?= 30

# Live dashboard defaults (10s interval, 15-minute horizon).
LIVE_INTERVAL_SECS ?= 10
LIVE_HORIZON ?= 90
LIVE_METRICS ?= cpu_percent,memory_percent

# Show available targets.
help:
	@echo "Targets:"
	@echo "  up              Start InfluxDB/Prometheus/Grafana"
	@echo "  down            Stop containers"
	@echo "  venv            Create venv (.venv)"
	@echo "  install         Install Python dependencies"
	@echo "  collect         Start local metrics collection"
	@echo "  train-linear    Train Linear Regression model"
	@echo "  train-gboost    Train Gradient Boosting model"
	@echo "  train-arima     Train ARIMA model"
	@echo "  train-cnn       Train CNN model"
	@echo "  train-lstm      Train LSTM model"
	@echo "  train-tft       Train TFT model"
	@echo "  train-all       Train all six models"
	@echo "  forecast        Run forecast with CNN model"
	@echo "  anomalies       Detect anomalies"
	@echo "  evaluate        Evaluate models on holdout"
	@echo "  compare         Compare all six forecasts"
	@echo "  start-dashboard Start dashboards + live forecasts + spike detection"
	@echo "  stop-dashboard  Stop live collectors (WSL/Linux only)"

# Bring up the docker services.
up:
	docker compose up -d

# Stop docker services.
down:
	docker compose down

# Create a local virtual environment.
venv:
	$(PYTHON) -m venv .venv

# Install project dependencies.
install:
	$(PYTHON) -m pip install -r requirements.txt

# Collect metrics to CSV/Influx.
collect:
	$(PYTHON) -m src.collect_metrics --interval-seconds 5 --csv-path $(CSV_PATH) --duration-minutes $(DURATION_MINUTES)

# Train individual models.
train-linear:
	$(PYTHON) -m src.train --model linear --metric $(METRIC) --csv-path $(CSV_PATH)

train-gboost:
	$(PYTHON) -m src.train --model gboost --metric $(METRIC) --csv-path $(CSV_PATH)

train-arima:
	$(PYTHON) -m src.train --model arima --metric $(METRIC) --csv-path $(CSV_PATH)

train-cnn:
	$(PYTHON) -m src.train --model cnn --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)

train-lstm:
	$(PYTHON) -m src.train --model lstm --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)

train-tft:
	$(PYTHON) -m src.train --model tft --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)

# Train all models sequentially.
train-all:
	$(PYTHON) -m src.train --model linear --metric $(METRIC) --csv-path $(CSV_PATH)
	$(PYTHON) -m src.train --model gboost --metric $(METRIC) --csv-path $(CSV_PATH)
	$(PYTHON) -m src.train --model arima --metric $(METRIC) --csv-path $(CSV_PATH)
	$(PYTHON) -m src.train --model cnn --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)
	$(PYTHON) -m src.train --model lstm --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)
	$(PYTHON) -m src.train --model tft --metric $(METRIC) --csv-path $(CSV_PATH) --epochs $(EPOCHS)

# Forecast a single metric using the CNN model.
forecast:
	$(PYTHON) -m src.forecast --model cnn --metric $(METRIC) --csv-path $(CSV_PATH) --threshold $(THRESHOLD)

# Run anomaly detection on CSV data.
anomalies:
	$(PYTHON) -m src.detect_anomalies --metric $(METRIC) --csv-path $(CSV_PATH) --only-anomalies

# Evaluate models on a holdout split.
evaluate:
	$(PYTHON) -m src.evaluate --metric $(METRIC) --csv-path $(CSV_PATH) --test-size $(TEST_SIZE) --window $(WINDOW) --output data/evaluation_results.json

# Compare forecasts across all models.
compare:
	$(PYTHON) -m src.compare_forecasts --metric $(METRIC) --csv-path $(CSV_PATH) --window $(WINDOW) --horizon $(HORIZON)

# Start Docker + live collectors (PowerShell on Windows, background on Linux/WSL).
start-dashboard:
	docker compose up -d
	@if command -v powershell >/dev/null 2>&1; then \
		powershell -Command "Start-Process -FilePath $(PYTHON) -ArgumentList '-m src.collect_metrics --interval-seconds $(LIVE_INTERVAL_SECS) --csv-path $(CSV_PATH) --duration-minutes $(DURATION_MINUTES)'"; \
		powershell -Command "Start-Process -FilePath $(PYTHON) -ArgumentList '-m src.realtime_forecast --metrics $(LIVE_METRICS) --csv-path $(CSV_PATH) --window $(WINDOW) --horizon $(LIVE_HORIZON) --interval-seconds $(LIVE_INTERVAL_SECS)'"; \
	else \
		$(PYTHON) -m src.collect_metrics --interval-seconds $(LIVE_INTERVAL_SECS) --csv-path $(CSV_PATH) --duration-minutes $(DURATION_MINUTES) & \
		$(PYTHON) -m src.realtime_forecast --metrics $(LIVE_METRICS) --csv-path $(CSV_PATH) --window $(WINDOW) --horizon $(LIVE_HORIZON) --interval-seconds $(LIVE_INTERVAL_SECS) & \
		echo "Started collectors in background."; \
	fi
	@echo "Open Grafana at http://localhost:3000 (admin/admin)"

# Stop live collectors (Linux/WSL only).
stop-dashboard:
	@pkill -f "src.collect_metrics" || true
	@pkill -f "src.realtime_forecast" || true
	@echo "Stopped live collectors (if running)."
