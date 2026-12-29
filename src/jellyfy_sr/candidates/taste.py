"""C6 User taste — embedding neighbors, or a genre profile fallback."""

from __future__ import annotations

from collections import Counter

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine, jaccard
from jellyfy_sr.domain.candidate import TASTE, Candidate, RecommendationContext, attach_ranks, scored


class TasteGenerator:
    name = TASTE

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        taste_vectors = [
            vector
            for vector in (catalog.user_taste, catalog.user_recent_taste)
            if vector is not None
        ]
        if taste_vectors and catalog.metadata_embeddings:
            scores = {
                track_id: max(cosine(user_taste, vector) for user_taste in taste_vectors)
                for track_id, vector in catalog.metadata_embeddings.items()
                if track_id in catalog.tracks
            }
            candidates = [scored(track_id, TASTE, score) for track_id, score in scores.items() if score > 0]
            return attach_ranks(candidates, TASTE)[:limit]

        profile: Counter[str] = Counter()
        for state in catalog.user_tracks.values():
            track = catalog.tracks.get(state.track_id)
            if track is None:
                continue
            weight = 2 if state.is_favorite else max(1, state.play_count)
            profile.update({genre.lower(): weight for genre in track.genres})
        for state in catalog.user_artists.values():
            artist = catalog.artists.get(state.artist_id)
            if artist is None:
                continue
            weight = 2 if state.is_favorite else 1
            profile.update({genre.lower(): weight for genre in artist.genres})
        if not profile:
            return []
        top = {genre for genre, _ in profile.most_common(12)}
        candidates = []
        for track in catalog.tracks.values():
            score = jaccard(top, {genre.lower() for genre in track.genres})
            if score > 0:
                candidates.append(scored(track.id, TASTE, score))
        return attach_ranks(candidates, TASTE)[:limit]
