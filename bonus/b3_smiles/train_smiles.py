from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bonus.b3_smiles._train_utils import evaluate_mse


def train_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict[str, list[float]]:

    if epochs < 1 or lr <= 0:
        raise ValueError(f"epochs and lr must be positive: {epochs}, {lr}")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_sq = 0.0
        total_samples = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(input_ids, attention_mask)
            loss = criterion(preds.squeeze(-1), target)
            loss.backward()
            optimizer.step()
            running_sq += loss.item() * target.numel()
            total_samples += target.numel()

        train_loss = running_sq / total_samples
        val_loss = evaluate_mse(model, val_loader, device=device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_mse: {train_loss:.4f} | "
            f"val_mse: {val_loss:.4f}",
            flush=True,
        )

    return history
