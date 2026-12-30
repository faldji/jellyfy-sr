"""C3 Artist similarity — similar artists, then their tracks."""

from __future__ import annotations

import uuid

from jellyfy_sr.candidates.album_similarity import seed_artist_ids
from jellyfy_sr.candidates.catalog import CatalogSnapshot, jaccard, tokenize
from jellyfy_sr.domain.candidate import ARTIST_SIMILARITY, Candidate, RecommendationContext, attach_ranks, scored
from jellyfy_sr.domain.recommendation import RecommendationType


class ArtistSimilarityGenerator:
    name = ARTIST_SIMILARITY

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        seeds = _seed_artists(context, catalog)
        if not seeds:
            return []
        similar: dict[uuid.UUID, float] = {}
        for seed_id in seeds:
            seed = catalog.artists.get(seed_id)
            if seed is None:
                continue
            seed_tokens = tokenize(seed.name, *seed.genres, *seed.tags)
            seed_meta = set(seed.genres) | set(seed.tags)
            for artist in catalog.artists.values():
                if artist.id == seed_id:
                    continue
                meta = jaccard(seed_meta, set(artist.genres) | set(artist.tags))
                name = jaccard(seed_tokens, tokenize(artist.name, *artist.genres, *artist.tags))
                score = 0.65 * meta + 0.35 * name
                if score <= 0:
                    continue
                similar[artist.id] = max(similar.get(artist.id, 0.0), score)

        ranked_artists = sorted(similar.items(), key=lambda item: item[1], reverse=True)[:40]
        scores: dict[uuid.UUID, float] = {}
        for artist_id, artist_score in ranked_artists:
            for track in catalog.tracks_for_artist(artist_id):
                scores[track.id] = max(scores.get(track.id, 0.0), artist_score)
        # Also include other tracks by the seed artists (not the current seed track).
        for seed_id in seeds:
            for track in catalog.tracks_for_artist(seed_id):
                if track.id == context.seed_track_id or track.id == context.current_track_id:
                    continue
                scores[track.id] = max(scores.get(track.id, 0.0), 0.7)

        candidates = [scored(track_id, ARTIST_SIMILARITY, score) for track_id, score in scores.items()]
        return attach_ranks(candidates, ARTIST_SIMILARITY)[:limit]


def _seed_artists(context: RecommendationContext, catalog: CatalogSnapshot) -> list[uuid.UUID]:
    if context.surface is RecommendationType.ALBUM_RADIO and context.seed_album_id:
        album_artists = seed_artist_ids(context.seed_album_id, catalog)
        if album_artists:
            return album_artists
    seeds: list[uuid.UUID] = []
    if context.seed_artist_id:
        seeds.append(context.seed_artist_id)
    if context.seed_track_id and context.seed_track_id in catalog.tracks:
        artist_id = catalog.tracks[context.seed_track_id].artist_id
        if artist_id:
            seeds.append(artist_id)
    if context.current_track_id and context.current_track_id in catalog.tracks:
        artist_id = catalog.tracks[context.current_track_id].artist_id
        if artist_id:
            seeds.append(artist_id)
    if not seeds:
        seeds.extend(
            artist_id
            for artist_id, state in sorted(
                catalog.user_artists.items(),
                key=lambda item: (item[1].is_favorite, item[1].play_count),
                reverse=True,
            )[:5]
        )
    return list(dict.fromkeys(seeds))
