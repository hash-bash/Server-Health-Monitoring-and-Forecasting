"""LSTM model utilities for sequence forecasting."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 1


class LSTMTimeSeries(nn.Module):
    def __init__(self, horizon: int, hidden_size: int = DEFAULT_HIDDEN_SIZE, num_layers: int = DEFAULT_NUM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        outputs, _ = self.lstm(x)
        last = outputs[:, -1, :]
        return self.fc(last)


def train_lstm(
    X: torch.Tensor,
    y: torch.Tensor,
    horizon: int,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    verbose: bool = False,
) -> tuple[LSTMTimeSeries, float]:
    model = LSTMTimeSeries(horizon)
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
            print(f"[lstm] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(X)
        mae = torch.mean(torch.abs(preds - y)).item()

    return model, float(mae)


def save_lstm(model: LSTMTimeSeries, path: str, scaler: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "scaler": scaler}, path)


def load_lstm(path: str, horizon: int) -> tuple[LSTMTimeSeries, dict | None]:
    model = LSTMTimeSeries(horizon)
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        scaler = payload.get("scaler")
    else:
        model.load_state_dict(payload)
        scaler = None
    model.eval()
    return model, scaler
