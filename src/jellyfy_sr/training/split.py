"""Chronological 70/15/15 split by recommendation request."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from jellyfy_sr.training.dataset import TrainingExample


@dataclass(frozen=True)
class DatasetSplit:
    train: list[TrainingExample]
    validation: list[TrainingExample]
    test: list[TrainingExample]

    @property
    def all_examples(self) -> list[TrainingExample]:
        return [*self.train, *self.validation, *self.test]


def chronological_split(
    examples: list[TrainingExample],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> DatasetSplit:
    """Split on request time. Never shuffles rows across the temporal boundary."""
    del test_fraction  # remainder after train/val is the test slice
    if not examples:
        return DatasetSplit([], [], [])

    by_request: dict[UUID, list[TrainingExample]] = {}
    request_time: dict[UUID, datetime] = {}
    for example in examples:
        by_request.setdefault(example.request_id, []).append(example)
        current = request_time.get(example.request_id)
        if current is None or example.requested_at < current:
            request_time[example.request_id] = example.requested_at

    ordered_ids = sorted(by_request, key=lambda request_id: (request_time[request_id], request_id.hex))
    total = len(ordered_ids)
    n_train, n_val, n_test = _counts(total, train_fraction, validation_fraction)

    train_ids = set(ordered_ids[:n_train])
    val_ids = set(ordered_ids[n_train : n_train + n_val])
    test_ids = set(ordered_ids[n_train + n_val : n_train + n_val + n_test])

    def take(selected: set[UUID]) -> list[TrainingExample]:
        rows: list[TrainingExample] = []
        for request_id in ordered_ids:
            if request_id not in selected:
                continue
            group = sorted(by_request[request_id], key=lambda item: (item.position, item.impression_id.hex))
            rows.extend(group)
        return rows

    return DatasetSplit(train=take(train_ids), validation=take(val_ids), test=take(test_ids))


def _counts(total: int, train_fraction: float, validation_fraction: float) -> tuple[int, int, int]:
    if total < 3:
        return total, 0, 0
    n_train = int(total * train_fraction)
    n_val = int(total * validation_fraction)
    n_train = max(1, n_train)
    n_val = max(1, n_val)
    n_test = total - n_train - n_val
    if n_test < 1:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        n_test = total - n_train - n_val
    return n_train, n_val, max(0, n_test)
