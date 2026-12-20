"""Long-term and recent user taste vectors from content embeddings + behavior."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone

import numpy as np

from jellyfy_sr.embeddings.vector import weighted_mean

DEFAULT_RECENT_WINDOW = 50


def taste_vector(
    states: list[tuple[uuid.UUID, float, datetime | None]],
    embeddings: dict[uuid.UUID, tuple[float, ...] | np.ndarray],
    *,
    recent_n: int | None = None,
) -> np.ndarray | None:
    """`states` is (track_id, weight, last_played_at)."""
    ranked = [item for item in states if item[0] in embeddings and item[1] > 0]
    if recent_n is not None:
        ranked = sorted(ranked, key=lambda item: _when(item[2]), reverse=True)[:recent_n]
    if not ranked:
        return None
    return weighted_mean((embeddings[track_id] for track_id, _weight, _when in ranked), (weight for _track, weight, _when in ranked))


def _when(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def state_weight(*, is_favorite: bool, play_count: int, total_play_ms: int) -> float:
    if is_favorite:
        base = 2.0
    elif play_count <= 0:
        return 0.0
    else:
        base = math.log1p(play_count)
    if total_play_ms and total_play_ms < 10_000:
        base *= 0.4
    return float(base)
