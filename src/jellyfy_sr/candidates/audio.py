"""C5 Audio — nearest neighbors in audio embeddings when available."""

from __future__ import annotations

import uuid

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine
from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, Candidate, RecommendationContext, attach_ranks, scored


class AudioSimilarityGenerator:
    name = AUDIO_SIMILARITY

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        if not catalog.audio_embeddings:
            return []
        seeds = [
            track_id
            for track_id in (context.seed_track_id, context.current_track_id)
            if track_id and track_id in catalog.audio_embeddings
        ]
        if not seeds and catalog.session_track_ids:
            seeds = [track_id for track_id in catalog.session_track_ids if track_id in catalog.audio_embeddings][:3]
        if not seeds:
            seeds = [
                track_id
                for track_id, state in sorted(
                    catalog.user_tracks.items(),
                    key=lambda item: (item[1].is_favorite, item[1].play_count),
                    reverse=True,
                )
                if track_id in catalog.audio_embeddings
            ][:3]
        if not seeds:
            return []

        scores: dict[uuid.UUID, float] = {}
        for seed in seeds:
            seed_vec = catalog.audio_embeddings[seed]
            for track_id, vector in catalog.audio_embeddings.items():
                if track_id == seed or track_id not in catalog.tracks:
                    continue
                score = cosine(seed_vec, vector)
                if score > 0:
                    scores[track_id] = max(scores.get(track_id, 0.0), score)
        candidates = [scored(track_id, AUDIO_SIMILARITY, score) for track_id, score in scores.items()]
        return attach_ranks(candidates, AUDIO_SIMILARITY)[:limit]
