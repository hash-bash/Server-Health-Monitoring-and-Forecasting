"""Storage helpers for writing metrics to InfluxDB and CSV."""

from influxdb_client import InfluxDBClient, Point, WriteOptions

from src.config import get_settings


def write_to_influx(record: dict) -> None:
    settings = get_settings()
    with InfluxDBClient(
        url=settings.influx_url,
        token=settings.influx_token,
        org=settings.influx_org,
    ) as client:
        write_api = client.write_api(write_options=WriteOptions(batch_size=1))
        point = Point("pc_metrics")
        for key, value in record.items():
            if key == "timestamp":
                continue
            point = point.field(key, float(value))
        point = point.time(record["timestamp"])
        write_api.write(bucket=settings.influx_bucket, record=point)


def append_to_csv(path: str, record: dict, columns: list[str]) -> None:
    import csv
    from pathlib import Path

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not file_path.exists()
    with file_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow(record)
