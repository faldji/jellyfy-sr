"""C1 Personal — favorites, recency, frequency, forgotten, unexplored."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from jellyfy_sr.candidates.catalog import CatalogSnapshot
from jellyfy_sr.domain.candidate import PERSONAL, Candidate, RecommendationContext, attach_ranks, scored
from jellyfy_sr.db.repositories import utcnow

FORGOTTEN_AFTER = timedelta(days=60)


class PersonalGenerator:
    name = PERSONAL

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        now = utcnow()
        scores: dict = {}

        def bump(track_id, value: float) -> None:
            scores[track_id] = max(scores.get(track_id, 0.0), value)

        favorite_artists = {
            artist_id
            for artist_id, state in catalog.user_artists.items()
            if state.is_favorite or state.play_count >= 3
        }

        for state in catalog.user_tracks.values():
            if state.track_id not in catalog.tracks:
                continue
            if state.is_favorite:
                bump(state.track_id, 1.0)
            if state.play_count:
                bump(state.track_id, min(0.95, 0.35 + 0.15 * math.log1p(state.play_count)))
            if state.last_played_at is not None:
                age_days = _age_days(state.last_played_at, now)
                bump(state.track_id, max(0.2, 0.9 - age_days / 90.0))
            duration = catalog.tracks[state.track_id].duration_ms or 0
            if duration and state.total_play_ms >= 0.75 * duration:
                bump(state.track_id, 0.85)
            if (state.is_favorite or state.play_count >= 3) and state.last_played_at:
                if _aware(state.last_played_at) < now - FORGOTTEN_AFTER:
                    bump(state.track_id, 0.8)

        for track in catalog.tracks.values():
            if track.artist_id in favorite_artists:
                state = catalog.user_tracks.get(track.id)
                if state is None or state.play_count == 0:
                    bump(track.id, 0.55)
                else:
                    bump(track.id, 0.4)

        candidates = [scored(track_id, PERSONAL, score) for track_id, score in scores.items() if score > 0]
        return attach_ranks(candidates, PERSONAL)[:limit]


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _age_days(when: datetime, now: datetime) -> float:
    return max(0.0, (_aware(now) - _aware(when)).total_seconds() / 86400.0)
