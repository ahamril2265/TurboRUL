"""LSTM regressor (PyTorch) and its training loop."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    """Make a run repeatable: Python, NumPy and PyTorch RNGs, plus deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class LSTMRegressor(nn.Module):
    """2-layer LSTM -> take the last time step -> dense layer -> 1 number (scaled RUL).

    The LSTM reads the window cycle by cycle, keeping a memory (cell state) that can retain slow
    trends and forget noise. The hidden state after the last cycle summarises the whole window.
    """

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, window, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@dataclass
class TrainResult:
    best_epoch: int
    best_val_rmse: float
    history: list[dict[str, float]] = field(default_factory=list)


def predict(model: nn.Module, X: np.ndarray, rul_cap: int, batch_size: int = 1024) -> np.ndarray:
    """Predict RUL in cycles (the network outputs RUL / rul_cap)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            outs.append(model(torch.from_numpy(X[i : i + batch_size])).numpy())
    return np.clip(np.concatenate(outs) * rul_cap, 0, None)


def train_lstm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    rul_cap: int,
    seed: int,
    ckpt_path: Path | None = None,
    hidden: int = 64,
    layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    batch_size: int = 256,
    max_epochs: int = 100,
    patience: int = 15,
) -> tuple[LSTMRegressor, TrainResult]:
    """Train with MSE + Adam, ReduceLROnPlateau, early stopping on validation RMSE (in cycles).

    Targets are divided by ``rul_cap`` so the network predicts values in [0, 1], which trains more
    stably than raw cycle counts. The best-validation weights are restored at the end.
    """
    set_seed(seed)
    model = LSTMRegressor(X_tr.shape[2], hidden, layers, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr / rul_cap)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    result = TrainResult(best_epoch=0, best_val_rmse=float("inf"))
    best_state, stale = None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(xb), n + len(xb)
        val_rmse = float(np.sqrt(np.mean((predict(model, X_val, rul_cap) - y_val) ** 2)))
        sched.step(val_rmse)
        result.history.append(
            {"epoch": epoch, "train_rmse": float(np.sqrt(total / n)) * rul_cap,
             "val_rmse": val_rmse, "lr": opt.param_groups[0]["lr"]}  # fmt: skip
        )
        if val_rmse < result.best_val_rmse - 1e-4:
            result.best_epoch, result.best_val_rmse, stale = epoch, val_rmse, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": best_state, "n_features": X_tr.shape[2], "hidden": hidden,
             "layers": layers, "dropout": dropout, "rul_cap": rul_cap, "window": X_tr.shape[1]},
            ckpt_path,
        )  # fmt: skip
    return model, result
