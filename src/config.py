"""Configuration loader for InfluxDB and Prometheus settings."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    influx_url: str = os.getenv("INFLUX_URL", "http://localhost:8086")
    influx_token: str = os.getenv("INFLUX_TOKEN", "local-token")
    influx_org: str = os.getenv("INFLUX_ORG", "local-org")
    influx_bucket: str = os.getenv("INFLUX_BUCKET", "server_health")
    prometheus_port: int = int(os.getenv("PROMETHEUS_PORT", "8000"))
    csv_path: str = os.getenv("CSV_PATH", "data/metrics.csv")


def get_settings() -> Settings:
    return Settings()
