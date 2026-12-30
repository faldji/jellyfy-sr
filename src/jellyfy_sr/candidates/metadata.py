"""Metadata candidate signals."""

from __future__ import annotations

import uuid

from jellyfy_sr.candidates.catalog import CatalogSnapshot, jaccard, tokenize
from jellyfy_sr.domain.candidate import METADATA, Candidate, RecommendationContext, attach_ranks, scored
from jellyfy_sr.domain.recommendation import RecommendationType

SIGNAL_FEATURES = (
    "genreSimilarity",
    "tagSimilarity",
    "artistIdentitySimilarity",
    "artistSimilarity",
    "albumSimilarity",
    "yearSimilarity",
    "decadeSimilarity",
    "titleSimilarity",
    "queryMatchSimilarity",
)


class MetadataGenerator:
    name = METADATA

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        if context.query:
            candidates = []
            for track in catalog.tracks.values():
                signals = metadata_query_signals(context.query, track, catalog)
                score = signals["queryMatchSimilarity"]
                if score > 0:
                    candidate = scored(track.id, METADATA, score)
                    candidate.feature_scores = signals
                    candidates.append(candidate)
            return attach_ranks(candidates, METADATA)[:limit]

        seeds = _seed_tracks(context, catalog)
        seed_profiles = [catalog.tracks[track_id] for track_id in seeds]
        if not seed_profiles:
            return []

        candidates = []
        for track in catalog.tracks.values():
            if track.id in seeds:
                continue
            signal_scores: dict[str, float] = {}
            for seed in seed_profiles:
                for name, value in metadata_similarity_signals(seed, track, catalog).items():
                    signal_scores[name] = max(signal_scores.get(name, 0.0), value)
            # This score is only for candidate ordering. FeatureBuilder receives the
            # individual measurements so the ranker never gets a pre-mixed score.
            score = max(signal_scores.values(), default=0.0)
            if score > 0:
                candidate = scored(track.id, METADATA, score)
                candidate.feature_scores = signal_scores
                candidates.append(candidate)
        return attach_ranks(candidates, METADATA)[:limit]


def metadata_similarity_signals(seed, candidate, catalog: CatalogSnapshot) -> dict[str, float]:
    signals = {
        "genreSimilarity": jaccard(
            {value.casefold() for value in seed.genres},
            {value.casefold() for value in candidate.genres},
        ),
        "tagSimilarity": jaccard(
            {value.casefold() for value in seed.tags},
            {value.casefold() for value in candidate.tags},
        ),
        "titleSimilarity": jaccard(tokenize(seed.title), tokenize(candidate.title)),
    }
    if seed.year and candidate.year:
        difference = abs(seed.year - candidate.year)
        signals["yearSimilarity"] = 1.0 / (1.0 + difference / 10.0)
        signals["decadeSimilarity"] = (
            1.0 if seed.year // 10 == candidate.year // 10 else 0.0
        )
    if seed.artist_id is not None and candidate.artist_id is not None:
        signals["artistIdentitySimilarity"] = float(seed.artist_id == candidate.artist_id)
        left = catalog.artists.get(seed.artist_id)
        right = catalog.artists.get(candidate.artist_id)
        if left and right:
            signals["artistSimilarity"] = jaccard(
                {value.casefold() for value in (*left.genres, *left.tags)},
                {value.casefold() for value in (*right.genres, *right.tags)},
            )
    if seed.album_id is not None and candidate.album_id is not None:
        signals["albumSimilarity"] = float(seed.album_id == candidate.album_id)
    return signals


def metadata_query_signals(query: str, track, catalog: CatalogSnapshot) -> dict[str, float]:
    query_tokens = tokenize(query)
    field_tokens = [
        tokenize(track.title),
        tokenize(str(track.year) if track.year else None),
        tokenize(*(track.genres or ())),
        tokenize(*(track.tags or ())),
    ]
    if track.artist_id and track.artist_id in catalog.artists:
        field_tokens.append(tokenize(catalog.artists[track.artist_id].name))
    matches = [jaccard(query_tokens, tokens) for tokens in field_tokens]
    return {
        "titleSimilarity": matches[0],
        "queryMatchSimilarity": max(matches, default=0.0),
    }


def _seed_tracks(context: RecommendationContext, catalog: CatalogSnapshot) -> list[uuid.UUID]:
    seeds: list[uuid.UUID] = []
    if context.seed_track_id:
        seeds.append(context.seed_track_id)
    if context.current_track_id and context.surface is not RecommendationType.ALBUM_RADIO:
        seeds.append(context.current_track_id)
    if context.seed_album_id:
        seeds.extend(track.id for track in catalog.tracks_for_album(context.seed_album_id)[:8])
    if context.seed_artist_id:
        seeds.extend(track.id for track in catalog.tracks_for_artist(context.seed_artist_id)[:8])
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
