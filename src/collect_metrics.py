"""Collect local system metrics, expose Prometheus, and persist records."""

import argparse
import json
import time
from pathlib import Path

import psutil
from prometheus_client import Gauge, start_http_server

from src.config import get_settings
from src.storage import append_to_csv, write_to_influx
from src.utils import utc_now_iso

METRIC_COLUMNS = [
    "timestamp",
    "cpu_percent",
    "memory_percent",
    "memory_used_gb",
    "memory_total_gb",
    "disk_used_percent",
    "net_sent_mb",
    "net_recv_mb",
    "api_requests_per_minute",
    "api_error_rate",
]

GAUGES = {
    "cpu_percent": Gauge("cpu_percent", "CPU utilization percent"),
    "memory_percent": Gauge("memory_percent", "Memory utilization percent"),
    "memory_used_gb": Gauge("memory_used_gb", "Memory used in GB"),
    "memory_total_gb": Gauge("memory_total_gb", "Memory total in GB"),
    "disk_used_percent": Gauge("disk_used_percent", "Disk usage percent"),
    "net_sent_mb": Gauge("net_sent_mb", "Network sent in MB"),
    "net_recv_mb": Gauge("net_recv_mb", "Network received in MB"),
    "api_requests_per_minute": Gauge("api_requests_per_minute", "API requests per minute"),
    "api_error_rate": Gauge("api_error_rate", "API error rate"),
}


def read_api_metrics(path: str | None) -> dict:
    if not path:
        return {"api_requests_per_minute": 0.0, "api_error_rate": 0.0}

    api_path = Path(path)
    if not api_path.exists():
        return {"api_requests_per_minute": 0.0, "api_error_rate": 0.0}

    try:
        payload = json.loads(api_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"api_requests_per_minute": 0.0, "api_error_rate": 0.0}

    return {
        "api_requests_per_minute": float(payload.get("requests_per_minute", 0.0)),
        "api_error_rate": float(payload.get("error_rate", 0.0)),
    }


def collect_once(api_metrics_path: str | None) -> dict:
    memory = psutil.virtual_memory()
    disk_path = Path.home().anchor or "/"
    disk = psutil.disk_usage(disk_path)
    net = psutil.net_io_counters()
    api_metrics = read_api_metrics(api_metrics_path)

    return {
        "timestamp": utc_now_iso(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_percent": memory.percent,
        "memory_used_gb": round(memory.used / (1024**3), 3),
        "memory_total_gb": round(memory.total / (1024**3), 3),
        "disk_used_percent": disk.percent,
        "net_sent_mb": round(net.bytes_sent / (1024**2), 3),
        "net_recv_mb": round(net.bytes_recv / (1024**2), 3),
        "api_requests_per_minute": api_metrics["api_requests_per_minute"],
        "api_error_rate": api_metrics["api_error_rate"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect local PC metrics.")
    parser.add_argument("--interval-seconds", type=int, default=5)
    parser.add_argument("--duration-minutes", type=int, default=None)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--disable-influx", action="store_true")
    parser.add_argument("--api-metrics-json", type=str, default=None)
    args = parser.parse_args()

    settings = get_settings()
    csv_path = args.csv_path or settings.csv_path

    start_http_server(settings.prometheus_port)

    print(f"Starting metrics collection to {csv_path}...")
    end_time = None
    if args.duration_minutes is not None and args.duration_minutes > 0:
        end_time = time.time() + (args.duration_minutes * 60)

    while True:
        record = collect_once(args.api_metrics_json)
        append_to_csv(csv_path, record, METRIC_COLUMNS)

        for key, gauge in GAUGES.items():
            gauge.set(float(record[key]))

        if not args.disable_influx:
            try:
                write_to_influx(record)
            except Exception as exc:
                print(f"InfluxDB write failed: {exc}")

        if end_time is not None and time.time() >= end_time:
            print("Stopping metrics collection (duration reached).")
            break

        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
