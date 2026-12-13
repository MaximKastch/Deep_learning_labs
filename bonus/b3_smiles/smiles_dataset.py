from __future__ import annotations

from typing import Protocol

import torch
from torch.utils.data import Dataset


class _TokenizerProtocol(Protocol):


    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str, add_special: bool = True) -> list[int]: ...


class ESOLDataset(Dataset):


    def __init__(
        self,
        smiles: list[str],
        targets: list[float],
        tokenizer: _TokenizerProtocol,
    ) -> None:
        if len(smiles) != len(targets):
            raise ValueError(
                f"smiles and targets length mismatch: "
                f"{len(smiles)} vs {len(targets)}"
            )
        if len(smiles) == 0:
            raise ValueError("ESOLDataset requires at least one sample.")
        self._smiles = list(smiles)
        self._targets = list(targets)
        self._tokenizer = tokenizer

    def __len__(self) -> int:

        return len(self._smiles)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:

        smiles = self._smiles[idx]
        input_ids = self._tokenizer.encode(smiles, add_special=True)
        if not input_ids:
            raise ValueError(f"Empty tokenization for SMILES {smiles!r} at index {idx}")
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "target": torch.tensor(self._targets[idx], dtype=torch.float),
        }
