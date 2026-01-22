"""1D CNN model utilities for time-series forecasting."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CNNTimeSeries(nn.Module):
    def __init__(self, window: int, horizon: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


def train_cnn(
    X: torch.Tensor,
    y: torch.Tensor,
    window: int,
    horizon: int,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    verbose: bool = False,
) -> tuple[CNNTimeSeries, float]:
    model = CNNTimeSeries(window, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if verbose:
            avg_loss = total_loss / max(len(loader), 1)
            print(f"[cnn] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(X)
        mae = torch.mean(torch.abs(preds - y)).item()

    return model, float(mae)


def save_cnn(model: CNNTimeSeries, path: str, scaler: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "scaler": scaler}, path)


def load_cnn(path: str, window: int, horizon: int) -> tuple[CNNTimeSeries, dict | None]:
    model = CNNTimeSeries(window, horizon)
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        scaler = payload.get("scaler")
    else:
        model.load_state_dict(payload)
        scaler = None
    model.eval()
    return model, scaler
