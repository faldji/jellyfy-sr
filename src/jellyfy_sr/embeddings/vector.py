"""Shared vector helpers for embeddings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def as_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def l2_normalize(values: Sequence[float] | np.ndarray) -> np.ndarray:
    vector = as_array(values)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def to_tuple(values: Sequence[float] | np.ndarray) -> tuple[float, ...]:
    return tuple(float(item) for item in as_array(values).tolist())


def cosine(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> float:
    a = as_array(left)
    b = as_array(right)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def weighted_mean(vectors: Iterable[Sequence[float] | np.ndarray], weights: Iterable[float]) -> np.ndarray | None:
    total = None
    weight_sum = 0.0
    for vector, weight in zip(vectors, weights, strict=True):
        if weight <= 0:
            continue
        array = as_array(vector) * float(weight)
        total = array if total is None else total + array
        weight_sum += float(weight)
    if total is None or weight_sum <= 0:
        return None
    return l2_normalize(total / weight_sum)


def pad_or_trim(values: Sequence[float] | np.ndarray, dims: int) -> np.ndarray:
    vector = as_array(values)
    if vector.size == dims:
        return vector
    if vector.size > dims:
        return vector[:dims]
    out = np.zeros(dims, dtype=np.float64)
    out[: vector.size] = vector
    return out
