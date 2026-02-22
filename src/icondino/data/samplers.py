from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Iterator
import random

from torch.utils.data import Sampler


@dataclass
class OperatorGroupSamplingConfig:
    enabled: bool = False
    group_by: str = "eqn_id"  # eqn_id | param
    records_per_operator: int = 2
    shuffle: bool = True


class OperatorGroupedBatchSampler(Sampler[list[int]]):
    """Batch sampler that increases probability of same-operator records in the same batch.

    The sampler forms batches by drawing groups and sampling multiple records per group.
    It falls back to random fill when a perfect grouping does not fit the requested batch size.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        dataset_len: int,
        group_keys_by_index: list[str],
        drop_last: bool = True,
        shuffle: bool = True,
        records_per_operator: int = 2,
        seed: int = 0,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if records_per_operator < 2:
            raise ValueError("records_per_operator must be >= 2")
        if len(group_keys_by_index) != dataset_len:
            raise ValueError("group_keys_by_index length mismatch")

        self.batch_size = int(batch_size)
        self.dataset_len = int(dataset_len)
        self.group_keys_by_index = list(group_keys_by_index)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.records_per_operator = int(records_per_operator)
        self.seed = int(seed)
        self._epoch = 0

        group_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, key in enumerate(self.group_keys_by_index):
            group_to_indices[key].append(idx)
        self.group_to_indices = dict(group_to_indices)
        self.group_keys = list(self.group_to_indices.keys())
        self.all_indices = list(range(self.dataset_len))

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_len // self.batch_size
        return (self.dataset_len + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        num_batches = len(self)

        group_keys = self.group_keys.copy()
        if self.shuffle:
            rng.shuffle(group_keys)
        group_ptr = 0

        for _ in range(num_batches):
            batch: list[int] = []
            used = set()
            target_group_chunks = max(1, self.batch_size // self.records_per_operator)

            for _chunk in range(target_group_chunks):
                if len(batch) >= self.batch_size:
                    break
                # Cycle through groups to avoid repeatedly hitting the same few groups.
                if not group_keys:
                    break
                key = group_keys[group_ptr % len(group_keys)]
                group_ptr += 1
                candidates = self.group_to_indices.get(key, [])
                if not candidates:
                    continue
                need = min(self.records_per_operator, self.batch_size - len(batch))
                if len(candidates) >= need:
                    # Prefer unique indices within batch.
                    shuffled = candidates.copy()
                    if self.shuffle:
                        rng.shuffle(shuffled)
                    picked = []
                    for idx in shuffled:
                        if idx not in used:
                            picked.append(idx)
                        if len(picked) == need:
                            break
                    # If group does not have enough unseen items for this batch, allow reuse within group.
                    if len(picked) < need:
                        for idx in shuffled:
                            picked.append(idx)
                            if len(picked) == need:
                                break
                else:
                    picked = [rng.choice(candidates) for _ in range(need)]

                for idx in picked:
                    batch.append(idx)
                    used.add(idx)
                    if len(batch) >= self.batch_size:
                        break

            # Fill remaining slots randomly (still prefer unseen indices in this batch)
            if len(batch) < self.batch_size:
                fill_pool = self.all_indices.copy()
                if self.shuffle:
                    rng.shuffle(fill_pool)
                for idx in fill_pool:
                    if idx in used:
                        continue
                    batch.append(idx)
                    used.add(idx)
                    if len(batch) >= self.batch_size:
                        break

            if len(batch) < self.batch_size and not self.drop_last:
                yield batch
            elif len(batch) == self.batch_size:
                yield batch
