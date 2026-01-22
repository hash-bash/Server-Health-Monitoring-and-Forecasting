"""Transformer-based time-series model utilities for forecasting."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_D_MODEL = 64
DEFAULT_NHEAD = 4
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.1


class TransformerTimeSeries(nn.Module):
    def __init__(
        self,
        window: int,
        horizon: int,
        d_model: int = DEFAULT_D_MODEL,
        nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, window, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = self.input_proj(x)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.encoder(x)
        last = x[:, -1, :]
        return self.fc(last)


def train_tft(
    X: torch.Tensor,
    y: torch.Tensor,
    window: int,
    horizon: int,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    verbose: bool = False,
) -> tuple[TransformerTimeSeries, float]:
    model = TransformerTimeSeries(window, horizon)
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
            print(f"[tft] epoch {epoch + 1}/{epochs} loss={avg_loss:.6f}")

    model.eval()
    with torch.no_grad():
        preds = model(X)
        mae = torch.mean(torch.abs(preds - y)).item()

    return model, float(mae)


def save_tft(model: TransformerTimeSeries, path: str, scaler: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "scaler": scaler}, path)


def load_tft(path: str, window: int, horizon: int) -> tuple[TransformerTimeSeries, dict | None]:
    model = TransformerTimeSeries(window, horizon)
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        scaler = payload.get("scaler")
    else:
        model.load_state_dict(payload)
        scaler = None
    model.eval()
    return model, scaler
