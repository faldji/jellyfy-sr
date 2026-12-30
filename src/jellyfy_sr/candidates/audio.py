"""C5 Audio — nearest neighbors in audio embeddings when available."""

from __future__ import annotations

import uuid
import math
from datetime import datetime, timezone

from jellyfy_sr.candidates.catalog import CatalogSnapshot, cosine
from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, Candidate, RecommendationContext, attach_ranks, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.embeddings.vector import weighted_mean
from jellyfy_sr.candidates.album_similarity import centered_similarities


class AudioSimilarityGenerator:
    name = AUDIO_SIMILARITY

    def generate(
        self, context: RecommendationContext, limit: int, catalog: CatalogSnapshot
    ) -> list[Candidate]:
        if not catalog.audio_embeddings:
            return []
        if context.surface is RecommendationType.ALBUM_RADIO and context.seed_album_id:
            # The current track is deliberately not a seed, so extensions don't drift.
            similarity = centered_similarities(context.seed_album_id, catalog)
            if similarity:
                candidates = [
                    scored(track_id, AUDIO_SIMILARITY, score)
                    for track_id, score in similarity.items()
                    if score > 0 and track_id != context.current_track_id
                ]
                candidates.sort(key=lambda item: item.source_scores[AUDIO_SIMILARITY], reverse=True)
                return attach_ranks(candidates, AUDIO_SIMILARITY)[:limit]
        explicit = [
            track_id
            for track_id in (context.seed_track_id, context.current_track_id)
            if track_id and track_id in catalog.audio_embeddings
        ]
        radio = [
            track_id
            for track_id in catalog.radio_seed_ids(context.seed_artist_id, context.seed_album_id)
            if track_id in catalog.audio_embeddings
        ]
        seed_ids = radio + explicit
        # A radio's own artist or album tracks stay eligible.
        excluded = set(explicit)
        if not seed_ids and catalog.session_track_ids:
            seed_ids = [track_id for track_id in catalog.session_track_ids if track_id in catalog.audio_embeddings][:3]
        if not seed_ids:
            seed_ids = [
                track_id
                for track_id, _state in sorted(
                    catalog.user_tracks.items(),
                    key=lambda item: (
                        item[1].last_played_at is not None,
                        item[1].last_played_at or datetime.min.replace(tzinfo=timezone.utc),
                        item[1].is_favorite,
                        item[1].play_count,
                    ),
                    reverse=True,
                )
                if track_id in catalog.audio_embeddings
            ][:3]
        seeds = list(dict.fromkeys(seed_ids))
        if not seeds:
            return []
        if not radio:
            excluded = set(seeds)

        seed_weights = [_seed_weight(track_id, catalog) for track_id in seeds]
        seed_vectors = [catalog.audio_embeddings[track_id] for track_id in seeds]
        profile_ids = [
            track_id
            for track_id in catalog.user_tracks
            if track_id in catalog.audio_embeddings
        ]
        profile_vectors = [catalog.audio_embeddings[track_id] for track_id in profile_ids]
        profile_weights = _temporal_weights(
            profile_ids,
            [_seed_weight(track_id, catalog) for track_id in profile_ids],
            catalog,
        )
        if not profile_vectors:
            profile_vectors, profile_weights = seed_vectors, seed_weights
        profile_result = weighted_mean(profile_vectors, profile_weights)
        profile = (
            tuple(float(value) for value in profile_result)
            if profile_result is not None
            else None
        )
        scores: dict[uuid.UUID, float] = {}
        recency_weights = _temporal_weights(seeds, seed_weights, catalog)
        for track_id, vector in catalog.audio_embeddings.items():
            if track_id in excluded or track_id not in catalog.tracks:
                continue
            # A radio seed must not score against itself.
            others = [index for index, seed in enumerate(seeds) if seed != track_id]
            similarities = [cosine(seed_vectors[index], vector) for index in others]
            if catalog.audio_aggregation == "recency_weighted":
                score = _weighted_average(similarities, [recency_weights[index] for index in others])
            elif catalog.audio_aggregation == "user_profile":
                score = cosine(profile, vector) if profile is not None else 0.0
            else:
                score = aggregate_audio_similarity(
                    similarities,
                    [seed_weights[index] for index in others],
                    strategy=catalog.audio_aggregation,
                )
            if score > 0:
                scores[track_id] = score
        candidates = [scored(track_id, AUDIO_SIMILARITY, score) for track_id, score in scores.items()]
        return attach_ranks(candidates, AUDIO_SIMILARITY)[:limit]


def aggregate_audio_similarity(
    similarities: list[float],
    weights: list[float],
    *,
    strategy: str = "max",
) -> float:
    if not similarities:
        return 0.0
    if len(similarities) != len(weights):
        raise ValueError("audio similarities and seed weights must have equal lengths")
    if strategy == "max":
        return max(similarities)
    if strategy in {"weighted_average", "recency_weighted"}:
        return _weighted_average(similarities, weights)
    if strategy == "user_profile":
        raise ValueError("user_profile similarity requires seed vectors")
    raise ValueError(f"unsupported audio aggregation strategy: {strategy}")


def _weighted_average(values: list[float], weights: list[float]) -> float:
    total = sum(max(weight, 0.0) for weight in weights)
    if total <= 0:
        return sum(values) / len(values) if values else 0.0
    return sum(value * max(weight, 0.0) for value, weight in zip(values, weights, strict=True)) / total


def _seed_weight(track_id, catalog: CatalogSnapshot) -> float:
    state = catalog.user_tracks.get(track_id)
    if state is None:
        return 1.0
    return 2.0 if state.is_favorite else max(1.0, math.log1p(state.play_count))


def _temporal_weights(
    track_ids: list[uuid.UUID],
    base_weights: list[float],
    catalog: CatalogSnapshot,
) -> list[float]:
    if not track_ids:
        return []
    if any(not math.isfinite(float(weight)) for weight in base_weights):
        raise ValueError("audio seed weights must be finite")
    half_life = catalog.audio_recency_half_life_days
    if not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("audio recency half-life must be finite and positive")
    if catalog.audio_missing_timestamp_policy not in {"recent", "neutral", "oldest"}:
        raise ValueError("unsupported audio missing-timestamp policy")
    as_of = catalog.audio_as_of
    ages: list[float | None] = []
    for track_id in track_ids:
        state = catalog.user_tracks.get(track_id)
        played_at = state.last_played_at if state else None
        if played_at is None or as_of is None:
            ages.append(None)
            continue
        if played_at.tzinfo is None:
            played_at = played_at.replace(tzinfo=timezone.utc)
        reference = as_of
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        ages.append(max(0.0, (reference - played_at).total_seconds() / 86400.0))
    known_ages = sorted(age for age in ages if age is not None)
    policy = catalog.audio_missing_timestamp_policy
    if policy == "recent" or not known_ages:
        missing_age = 0.0
    elif policy == "neutral":
        missing_age = known_ages[len(known_ages) // 2]
    else:
        missing_age = known_ages[-1] + half_life
    resolved_ages = [missing_age if age is None else age for age in ages]
    youngest = min(resolved_ages)
    return [
        max(0.0, float(weight))
        * math.exp(
            -math.log(2.0)
            * max(0.0, age - youngest)
            / half_life
        )
        for weight, age in zip(base_weights, resolved_ages, strict=True)
    ]
