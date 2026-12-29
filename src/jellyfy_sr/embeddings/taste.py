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
    as_of: datetime | None = None,
    half_life_days: float | None = 180.0,
) -> np.ndarray | None:
    """Build a taste centroid; states are (track_id, weight, last_played_at)."""
    if half_life_days is not None and half_life_days <= 0:
        raise ValueError("taste half-life must be positive")
    ranked = [item for item in states if item[0] in embeddings and item[1] > 0]
    if recent_n is not None:
        if recent_n <= 0:
            raise ValueError("recent_n must be positive")
        ranked = sorted(ranked, key=lambda item: _when(item[2]), reverse=True)[:recent_n]
    if not ranked:
        return None
    reference = _when(as_of) if as_of is not None else max(
        (_when(played_at) for _track_id, _weight, played_at in ranked if played_at is not None),
        default=None,
    )
    adjusted_weights = []
    for _track_id, weight, played_at in ranked:
        if played_at is None or reference is None or half_life_days is None:
            adjusted_weights.append(weight)
            continue
        age_days = max(0.0, (reference - _when(played_at)).total_seconds() / 86400.0)
        adjusted_weights.append(weight * math.exp(-math.log(2.0) * age_days / half_life_days))
    return weighted_mean(
        (embeddings[track_id] for track_id, _weight, _played_at in ranked),
        adjusted_weights,
    )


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
