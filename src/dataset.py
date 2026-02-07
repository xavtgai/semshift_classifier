from typing import Iterable, Optional

import torch
from torch.utils.data import Dataset


class ShiftDataset(Dataset):
    def __init__(self, source: Iterable, target: Iterable, y: Optional[Iterable] = None, train: bool = True):
        self.source = source
        self.target = target
        self.train = train
        if self.train:
            self.y = y

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        if self.train:
            return self.source[idx], self.target[idx], self.y[idx]
        return self.source[idx], self.target[idx]
