"""Demote recently shown tracks so repeated requests rotate. Never removes any."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone

from jellyfy_sr.policy.diversity import ScoredCandidate

# Showings of one track, after decay, at which the full penalty applies.
_SATURATION = 3.0


def apply_fatigue(
    items: list[ScoredCandidate],
    showings: Iterable[tuple[uuid.UUID, datetime]],
    *,
    now: datetime,
    penalty: float,
    half_life_hours: float,
) -> None:
    decayed: dict[uuid.UUID, float] = {}
    for track_id, shown_at in showings:
        if shown_at.tzinfo is None:
            shown_at = shown_at.replace(tzinfo=timezone.utc)
        age_hours = max(0.0, (now - shown_at).total_seconds() / 3600.0)
        decayed[track_id] = decayed.get(track_id, 0.0) + 0.5 ** (age_hours / half_life_hours)
    for item in items:
        amount = penalty * min(1.0, decayed.get(item.candidate.track_id, 0.0) / _SATURATION)
        item.relevance = max(0.0, item.relevance - amount)
        item.final = item.relevance
