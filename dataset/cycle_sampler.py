"""Batch sampler that guarantees observed attribute-object 4-cycles.

This sampler is deliberately separate from the project's existing samplers.
It operates on a training dataset's ``data_info`` metadata and yields complete
batches, so every distributed rank receives at least one valid composition
cycle for the cycle-consistency loss.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import combinations
from typing import Iterator, List, Sequence, Tuple

from torch.utils.data import Sampler


Pair = Tuple[str, str]
Cycle = Tuple[Pair, Pair, Pair, Pair]


class CompositionCycleBatchSampler(Sampler[List[int]]):
    """Yield batches containing 2-by-2 attribute-object cycles.

    Each yielded batch includes ``num_cycles`` independent cycles, each
    contributing one image from each of ``(a1, o1), (a1, o2), (a2, o1), (a2, o2)``.
    The rest of the batch is filled with ordinary randomly sampled training
    examples.  It is rank-aware and has the same number of batches on every rank.
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = True,
        num_cycles: int = 1,
    ):
        if num_cycles < 1:
            raise ValueError("num_cycles must be >= 1.")
        if batch_size < 4 * num_cycles:
            raise ValueError(
                f"CompositionCycleBatchSampler requires batch_size >= {4 * num_cycles} "
                f"(= 4 × num_cycles), got batch_size={batch_size}, num_cycles={num_cycles}."
            )
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.num_cycles = num_cycles
        self.epoch = 0

        records = dataset.data_info[dataset.split]
        self.indices_by_pair = self._build_indices_by_pair(records)
        self.cycles = self._find_cycles(self.indices_by_pair)
        if not self.cycles:
            raise ValueError(
                "No observed attribute-object 4-cycles were found in the training split. "
                "Disable use_cycle_sampler or choose a split with composition cycles."
            )

        self.indices = list(range(len(records)))
        global_batch_size = batch_size * num_replicas
        if drop_last:
            self.num_batches = len(self.indices) // global_batch_size
        else:
            self.num_batches = math.ceil(len(self.indices) / global_batch_size)
        if self.num_batches == 0:
            raise ValueError(
                f"Dataset has {len(self.indices)} samples, fewer than one global batch of "
                f"{global_batch_size}."
            )

    @staticmethod
    def _build_indices_by_pair(records) -> dict[Pair, List[int]]:
        indices_by_pair = defaultdict(list)
        for index, record in enumerate(records):
            indices_by_pair[(record["attr"], record["obj"])].append(index)
        return dict(indices_by_pair)

    @staticmethod
    def _find_cycles(indices_by_pair: dict[Pair, List[int]]) -> List[Cycle]:
        attr_to_objs = defaultdict(set)
        for attr, obj in indices_by_pair:
            attr_to_objs[attr].add(obj)

        cycles = []
        attrs = sorted(attr_to_objs)
        for attr_1, attr_2 in combinations(attrs, 2):
            shared_objs = sorted(attr_to_objs[attr_1] & attr_to_objs[attr_2])
            for obj_1, obj_2 in combinations(shared_objs, 2):
                cycles.append(
                    ((attr_1, obj_1), (attr_1, obj_2), (attr_2, obj_1), (attr_2, obj_2))
                )
        return cycles

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch * 100_003)
        cycles: Sequence[Cycle] = list(self.cycles)
        fillers = list(self.indices)
        if self.shuffle:
            rng.shuffle(cycles)
            rng.shuffle(fillers)

        # Rank offsets avoid every GPU repeatedly consuming the same cycle.
        cycle_offset = self.rank * self.num_batches * self.num_cycles
        filler_offset = self.rank * self.num_batches * (self.batch_size - 4 * self.num_cycles)
        for batch_number in range(self.num_batches):
            batch = []
            for c in range(self.num_cycles):
                cycle = cycles[(cycle_offset + batch_number * self.num_cycles + c) % len(cycles)]
                batch.extend(rng.choice(self.indices_by_pair[pair]) for pair in cycle)
            for fill_number in range(self.batch_size - 4 * self.num_cycles):
                index = (filler_offset + batch_number * (self.batch_size - 4 * self.num_cycles) + fill_number) % len(fillers)
                batch.append(fillers[index])
            if self.shuffle:
                rng.shuffle(batch)
            yield batch
