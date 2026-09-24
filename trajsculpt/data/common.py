from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

class DistributedEvalSampler(DistributedSampler):
    """Shard evaluation data without DistributedSampler padding duplicates."""

    def __init__(self, dataset: Dataset):
        if dist.is_available() and dist.is_initialized():
            replicas = dist.get_world_size()
            rank = dist.get_rank()
        else:
            replicas = 1
            rank = 0
        super().__init__(dataset, num_replicas=replicas, rank=rank, shuffle=False, drop_last=False)

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        if self.rank >= len(self.dataset):
            return 0
        return (len(self.dataset) - 1 - self.rank) // self.num_replicas + 1




def frame_key_from_path(filename: str) -> Tuple[str, str]:
    path = Path(filename)
    return path.parent.parent.name, path.stem


def normalize_split_limits(raw_limits: Optional[dict]) -> Dict[str, int]:
    if not raw_limits:
        return {}
    return {str(split): int(limit) for split, limit in raw_limits.items()}


class SequenceLimitedDataset(Dataset):
    def __init__(self, base_dataset: Dataset, sequence_limit: int):
        self.base_dataset = base_dataset
        self.indices = []
        counts = defaultdict(int)
        for index, filename in enumerate(base_dataset.points_datapath):
            sequence = Path(filename).parent.parent.name
            if counts[sequence] < int(sequence_limit):
                counts[sequence] += 1
                self.indices.append(index)
        if not self.indices:
            raise ValueError("No dataset frames remain after applying sequence limits")
        self.points_datapath = [base_dataset.points_datapath[index] for index in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.base_dataset[self.indices[index]]


def limit_dataset_sequences(dataset: Dataset, sequence_limit: Optional[int]):
    if sequence_limit is None:
        return dataset
    return SequenceLimitedDataset(dataset, sequence_limit)


def make_dataloader_kwargs(cfg: dict, is_train: bool) -> dict:
    if is_train:
        num_workers = int(cfg["train"].get("num_workers", 0))
    else:
        num_workers = int(cfg["train"].get("validation_num_workers", 0))
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(cfg["train"].get("pin_memory", True)),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(cfg["train"].get("persistent_workers", True))
        kwargs["prefetch_factor"] = int(cfg["train"].get("prefetch_factor", 2))
    else:
        kwargs["persistent_workers"] = False
    if is_train:
        kwargs["shuffle"] = bool(cfg["train"].get("shuffle", False))
    return kwargs
