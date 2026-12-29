"""C8 Exploration — retrieval_quality * uncertainty * novelty. No ranker calls."""

from __future__ import annotations

import math
from collections import Counter

from jellyfy_sr.candidates.catalog import CatalogSnapshot, jaccard
from jellyfy_sr.domain.candidate import EXPLORATION, Candidate, RecommendationContext, attach_ranks, scored


class ExplorationGenerator:
    name = EXPLORATION

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        user_genres: Counter[str] = Counter()
        for state in catalog.user_tracks.values():
            track = catalog.tracks.get(state.track_id)
            if track:
                user_genres.update(genre.lower() for genre in track.genres)
        profile = {genre for genre, _ in user_genres.most_common(8)}

        global_plays: Counter = Counter()
        listener_counts: Counter = Counter()
        for per_user in catalog.all_user_tracks.values():
            for state in per_user.values():
                global_plays[state.track_id] += state.play_count
                listener_counts[state.track_id] += 1

        n_users = max(1, len(catalog.all_user_tracks))
        candidates: list[Candidate] = []
        for track in catalog.tracks.values():
            state = catalog.user_tracks.get(track.id)
            user_plays = state.play_count if state else 0
            novelty = 1.0 / (1.0 + user_plays)
            listeners = listener_counts[track.id]
            uncertainty = 1.0 / (1.0 + listeners)
            quality = jaccard(profile, {genre.lower() for genre in track.genres})
            if quality == 0.0:
                # Popularity-adjusted prior so exploration is not random noise.
                quality = min(0.35, math.log1p(global_plays[track.id]) / math.log1p(max(1, n_users)))
            if quality == 0.0:
                quality = 0.05
            score = quality * uncertainty * novelty
            if score > 0:
                candidates.append(scored(track.id, EXPLORATION, score))
        return attach_ranks(candidates, EXPLORATION)[:limit]
