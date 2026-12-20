"""C4 Metadata/content — token/genre nearest neighbors, separate from artist similarity."""

from __future__ import annotations

import uuid

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine, jaccard, tokenize
from jellyfy_sr.domain.candidate import METADATA, Candidate, RecommendationContext, attach_ranks, scored


class MetadataGenerator:
    name = METADATA

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        if context.query:
            query_tokens = tokenize(context.query)
            scores = {
                track.id: jaccard(query_tokens, _track_tokens(track, catalog))
                for track in catalog.tracks.values()
            }
            candidates = [scored(track_id, METADATA, score) for track_id, score in scores.items() if score > 0]
            return attach_ranks(candidates, METADATA)[:limit]

        seeds = _seed_tracks(context, catalog)
        if not seeds:
            return []
        seed_profiles = [_track_tokens(catalog.tracks[track_id], catalog) for track_id in seeds if track_id in catalog.tracks]
        if not seed_profiles:
            return []
        seed_vectors = [catalog.metadata_embeddings[track_id] for track_id in seeds if track_id in catalog.metadata_embeddings]
        scores: dict[uuid.UUID, float] = {}
        for track in catalog.tracks.values():
            if track.id in seeds:
                continue
            tokens = _track_tokens(track, catalog)
            token_score = max((jaccard(profile, tokens) for profile in seed_profiles), default=0.0)
            embed_score = 0.0
            vector = catalog.metadata_embeddings.get(track.id)
            if vector and seed_vectors:
                embed_score = max(cosine(seed, vector) for seed in seed_vectors)
            score = 0.45 * token_score + 0.55 * embed_score if seed_vectors else token_score
            if score > 0:
                scores[track.id] = score
        candidates = [scored(track_id, METADATA, score) for track_id, score in scores.items()]
        return attach_ranks(candidates, METADATA)[:limit]


def _track_tokens(track, catalog: CatalogSnapshot) -> set[str]:
    artist_name = catalog.artists[track.artist_id].name if track.artist_id and track.artist_id in catalog.artists else ""
    year = str(track.year) if track.year else ""
    return tokenize(track.title, artist_name, year, *track.genres, *track.tags)


def _seed_tracks(context: RecommendationContext, catalog: CatalogSnapshot) -> list[uuid.UUID]:
    seeds: list[uuid.UUID] = []
    if context.seed_track_id:
        seeds.append(context.seed_track_id)
    if context.current_track_id:
        seeds.append(context.current_track_id)
    if context.seed_album_id:
        seeds.extend(track.id for track in catalog.tracks_for_album(context.seed_album_id)[:8])
    if not seeds:
        seeds.extend(
            track_id
            for track_id, state in sorted(
                catalog.user_tracks.items(),
                key=lambda item: (item[1].is_favorite, item[1].play_count),
                reverse=True,
            )[:5]
        )
    return [track_id for track_id in dict.fromkeys(seeds) if track_id in catalog.tracks]
