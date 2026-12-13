from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from bonus.b3_smiles.smiles_dataset import ESOLDataset


def load_esol(
    csv_path: str | Path,
    tokenizer=None,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[ESOLDataset, ESOLDataset, ESOLDataset, float, float]:

    if not (0.0 < val_frac < 1.0) or not (0.0 < test_frac < 1.0):
        raise ValueError(
            f"val_frac и test_frac должны быть в (0, 1), получено "
            f"val_frac={val_frac}, test_frac={test_frac}"
        )
    if val_frac + test_frac >= 1.0:
        raise ValueError(
            f"val_frac + test_frac должны быть < 1, получено {val_frac + test_frac}"
        )

    smiles_list, targets = _read_csv(Path(csv_path))
    n_total = len(smiles_list)

    n_test = round(n_total * test_frac)
    n_val = round(n_total * val_frac)
    n_train = n_total - n_val - n_test
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(
            f"Пустой сплит: n_train={n_train}, n_val={n_val}, n_test={n_test} "
            f"при n_total={n_total}"
        )

    generator = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n_total, generator=generator).tolist()

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    train_targets = torch.tensor([targets[i] for i in train_idx], dtype=torch.float)
    target_mean = float(train_targets.mean().item())
    target_std = float(train_targets.std(unbiased=False).item())
    if target_std == 0.0:
        target_std = 1.0

    def _subset(indices):

        norm_targets = [
            (targets[i] - target_mean) / target_std for i in indices
        ]
        return ESOLDataset(
            smiles=[smiles_list[i] for i in indices],
            targets=norm_targets,
            tokenizer=tokenizer,
        )
    return _subset(train_idx), _subset(val_idx), _subset(test_idx), target_mean, target_std


def esol_collate_fn(batch, pad_token_id: int):

    input_ids = [item["input_ids"] for item in batch]
    targets = torch.stack([item["target"] for item in batch])
    padded = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)

    attention_mask = (padded != pad_token_id).bool()
    return {"input_ids": padded, "attention_mask": attention_mask, "target": targets}


def _read_csv(path: Path):

    if not path.exists():
        raise FileNotFoundError(f"ESOL CSV не найден: {path}")
    smiles_list: list[str] = []
    targets: list[float] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smiles_list.append(row["smiles"])
            targets.append(float(row["measured log solubility in mols per litre"]))
    return smiles_list, targets
