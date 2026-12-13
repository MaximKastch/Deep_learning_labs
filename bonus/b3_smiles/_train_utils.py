from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:

    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_mse(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cpu",
) -> float:

    was_training = model.training
    model.eval()

    total_sq = 0.0
    total_n = 0
    try:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            target = batch["target"].to(device)
            preds = model(input_ids, mask).squeeze(-1)
            total_sq += ((preds - target) ** 2).sum().item()
            total_n += target.numel()
    finally:
        if was_training:
            model.train()

    return total_sq / max(total_n, 1)
