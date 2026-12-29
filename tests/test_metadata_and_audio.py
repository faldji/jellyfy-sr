"""Metadata signals, taste decay, audio aggregation and impression replay."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest

from jellyfy_sr.candidates.audio import AudioSimilarityGenerator, aggregate_audio_similarity
from jellyfy_sr.candidates.catalog import ArtistView, CatalogSnapshot, TrackView, UserTrackView
from jellyfy_sr.candidates.metadata import MetadataGenerator, metadata_similarity_signals
from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, METADATA, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.embeddings.taste import taste_vector
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.baseline import baseline_score
from jellyfy_sr.training.dataset import candidate_from_impression


def _catalog(tracks: list[TrackView], artists: list[ArtistView] = ()) -> CatalogSnapshot:
    return CatalogSnapshot(
        tracks={track.id: track for track in tracks},
        artists={artist.id: artist for artist in artists},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
    )


def test_metadata_candidates_publish_individual_signals() -> None:
    seed = TrackView(uuid4(), None, None, "Seed", 2000, ("rock",), ("guitar",), 180000)
    candidate = TrackView(uuid4(), None, None, "Other", 2000, ("rock",), ("live",), 180000)
    context = RecommendationContext(uuid4(), uuid4(), RecommendationType.TRACK_RADIO, seed_track_id=seed.id)

    result = MetadataGenerator().generate(context, 5, _catalog([seed, candidate]))

    assert result[0].track_id == candidate.id
    assert result[0].source_scores[METADATA] == 1.0
    assert result[0].feature_scores["genreSimilarity"] == 1.0
    assert result[0].feature_scores["tagSimilarity"] == 0.0


def test_metadata_similarity_exposes_artist_album_and_year_signals() -> None:
    artist_a, artist_b, album = uuid4(), uuid4(), uuid4()
    seed = TrackView(uuid4(), artist_a, album, "Night Ride", 2001, ("rock",), ("live",), 180000)
    candidate = TrackView(uuid4(), artist_b, album, "Day Ride", 2008, ("jazz",), ("live",), 180000)
    catalog = _catalog(
        [seed, candidate],
        [
            ArtistView(artist_a, "Artist A", ("rock",), ("acoustic",)),
            ArtistView(artist_b, "Artist B", ("rock",), ("acoustic",)),
        ],
    )

    signals = metadata_similarity_signals(seed, candidate, catalog)

    assert signals["genreSimilarity"] == 0.0
    assert signals["tagSimilarity"] == 1.0
    assert signals["artistIdentitySimilarity"] == 0.0
    assert signals["artistSimilarity"] == 1.0
    assert signals["albumSimilarity"] == 1.0
    assert signals["yearSimilarity"] == pytest.approx(1 / 1.7)
    assert signals["decadeSimilarity"] == 1.0
    assert signals["titleSimilarity"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("query", ["band name", "live"])
def test_metadata_search_matches_artist_and_tags(query: str) -> None:
    artist_id = uuid4()
    track = TrackView(uuid4(), artist_id, None, "Other Title", None, (), ("live",), 180000)
    catalog = _catalog([track], [ArtistView(artist_id, "Band Name", (), ())])
    context = RecommendationContext(uuid4(), uuid4(), RecommendationType.SEARCH, query=query)

    results = MetadataGenerator().generate(context, 5, catalog)

    assert results[0].source_scores[METADATA] == pytest.approx(1.0)
    assert results[0].feature_scores["queryMatchSimilarity"] == pytest.approx(1.0)


def test_taste_decay_has_exact_half_life_and_optional_recent_n() -> None:
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    old, recent = uuid4(), uuid4()
    embeddings = {old: (1.0, 0.0), recent: (0.0, 1.0)}
    states = [(old, 1.0, as_of - timedelta(days=10)), (recent, 1.0, as_of)]

    decayed = taste_vector(states, embeddings, as_of=as_of, half_life_days=10)
    selected = taste_vector(states, embeddings, as_of=as_of, half_life_days=10, recent_n=1)

    assert decayed[0] / decayed[1] == pytest.approx(0.5)
    assert selected == pytest.approx(np.array([0.0, 1.0]))


def test_taste_decay_handles_naive_missing_and_future_timestamps() -> None:
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    missing, naive, future = uuid4(), uuid4(), uuid4()
    embeddings = {missing: (1.0, 0.0, 0.0), naive: (0.0, 1.0, 0.0), future: (0.0, 0.0, 1.0)}
    result = taste_vector(
        [(missing, 1.0, None), (naive, 1.0, datetime(2026, 8, 1)), (future, 1.0, as_of + timedelta(days=20))],
        embeddings,
        as_of=as_of,
        half_life_days=10,
    )
    assert result[0] == pytest.approx(result[1])
    assert result[2] == pytest.approx(result[1])


def _audio_catalog(strategy: str) -> tuple[CatalogSnapshot, RecommendationContext, UUID]:
    old_id, recent_id, candidate_id = uuid4(), uuid4(), uuid4()
    user = uuid4()
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    catalog = CatalogSnapshot(
        tracks={
            track_id: TrackView(track_id, None, None, str(track_id), None, (), (), 180000)
            for track_id in (old_id, recent_id, candidate_id)
        },
        artists={},
        user_tracks={
            old_id: UserTrackView(user, old_id, False, 1, now - timedelta(days=10), 60000),
            recent_id: UserTrackView(user, recent_id, False, 1, now, 60000),
        },
        user_artists={},
        all_user_tracks={},
        audio_embeddings={old_id: (1.0, 0.0), recent_id: (0.0, 1.0), candidate_id: (0.9, 0.1)},
        audio_aggregation=strategy,
        audio_as_of=now,
        audio_recency_half_life_days=1.0,
    )
    context = RecommendationContext(
        user, uuid4(), RecommendationType.TRACK_RADIO, seed_track_id=old_id, current_track_id=recent_id
    )
    return catalog, context, candidate_id


@pytest.mark.parametrize(
    ("strategy", "weights", "expected"),
    [("max", [1.0, 1.0], 0.9), ("weighted_average", [1.0, 1.0], 0.5), ("recency_weighted", [0.0, 1.0], 0.1)],
)
def test_audio_similarity_aggregation_modes(strategy: str, weights: list[float], expected: float) -> None:
    assert aggregate_audio_similarity([0.9, 0.1], weights, strategy=strategy) == pytest.approx(expected)


@pytest.mark.parametrize(("strategy", "upper"), [("user_profile", 0.2), ("recency_weighted", 0.2)])
def test_audio_generator_downweights_old_seeds(strategy: str, upper: float) -> None:
    catalog, context, candidate_id = _audio_catalog(strategy)

    result = AudioSimilarityGenerator().generate(context, 5, catalog)

    score = next(item.source_scores[AUDIO_SIMILARITY] for item in result if item.track_id == candidate_id)
    assert score < upper


def test_candidate_impression_roundtrip_preserves_feature_and_rank_signals() -> None:
    track_id = uuid4()
    original = scored(track_id, METADATA, 0.75)
    original.feature_scores = {"genreSimilarity": 0.5}
    original.source_ranks[METADATA] = 3
    original.source_percentiles[METADATA] = 0.8
    impression = SimpleNamespace(
        track_id=track_id,
        candidate_sources=[METADATA],
        candidate_scores={
            **original.source_scores,
            "feature:genreSimilarity": 0.5,
            "rank:metadata": 3.0,
            "percentile:metadata": 0.8,
        },
    )

    restored = candidate_from_impression(impression)

    assert restored.source_scores == original.source_scores
    assert restored.feature_scores == original.feature_scores
    assert restored.source_ranks == original.source_ranks
    assert restored.source_percentiles == original.source_percentiles


def test_baseline_does_not_add_duplicate_year_or_genre_evidence() -> None:
    single = FeatureVector()
    single.set("genreSimilarity", 0.8)
    single.set("yearSimilarity", 0.5)
    repeated = FeatureVector()
    for name, value in (("genreSimilarity", 0.8), ("tagSimilarity", 0.8), ("yearSimilarity", 0.5), ("decadeSimilarity", 0.5)):
        repeated.set(name, value)

    assert baseline_score(single) == baseline_score(repeated)
