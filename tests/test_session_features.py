from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView
from jellyfy_sr.domain.candidate import PERSONAL, RecommendationContext, scored
from jellyfy_sr.domain.feedback import ListeningEventType
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.embeddings.audio import IDX_ENERGY
from jellyfy_sr.features.builder import FeatureBuilder
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.coldstart import apply_cold_start
from jellyfy_sr.policy.diversity import ScoredCandidate
from jellyfy_sr.policy.surface import apply_surface


def _track() -> TrackView:
    return TrackView(uuid4(), None, None, "Song", 2000, ("rock",), (), 180000)


def _event(session_id, track_id, when, event_type, user_id=None):
    return SimpleNamespace(
        session_id=session_id,
        track_id=track_id,
        occurred_at=when,
        event_type=event_type,
        user_id=user_id,
    )


def test_session_features_use_as_of_events_only() -> None:
    user = uuid4()
    session_id = uuid4()
    track = _track()
    start = datetime(2026, 8, 1, 12, 0, tzinfo=timezone.utc)
    as_of = start + timedelta(minutes=20)
    later = as_of + timedelta(minutes=10)
    events = [
        _event(session_id, track.id, start, ListeningEventType.PLAY_START, user),
        _event(session_id, track.id, start + timedelta(minutes=4), ListeningEventType.PLAY_COMPLETE, user),
        _event(session_id, uuid4(), start + timedelta(minutes=5), ListeningEventType.SKIP, user),
        _event(session_id, uuid4(), later, ListeningEventType.SKIP, user),
    ]
    catalog = CatalogSnapshot(
        tracks={track.id: track},
        artists={},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
        session_track_ids=[track.id],
    )
    context = RecommendationContext(
        user_id=user,
        server_id=uuid4(),
        surface=RecommendationType.NEXT,
        session_id=session_id,
    )
    features = FeatureBuilder(catalog, events).build(context, scored(track.id, PERSONAL, 1.0), as_of)
    assert features.is_available("sessionDuration") is True
    assert features.get("sessionDuration") == 5.0
    assert features.is_available("recentSessionSkipRate") is True
    assert features.get("recentSessionSkipRate") == pytest.approx(1 / 3)
    assert features.get("recentSessionCompletionRate") == pytest.approx(0.5)
    assert features.get("tracksPlayedThisSession") == 2.0


def test_energy_continuity_from_audio_embeddings() -> None:
    prev = _track()
    cand = _track()
    low = [0.0] * 64
    high = [0.0] * 64
    low[IDX_ENERGY] = 0.1
    high[IDX_ENERGY] = 0.9
    catalog = CatalogSnapshot(
        tracks={prev.id: prev, cand.id: cand},
        artists={},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
        session_track_ids=[prev.id],
        audio_embeddings={prev.id: tuple(low), cand.id: tuple(high)},
    )
    context = RecommendationContext(user_id=uuid4(), server_id=uuid4(), surface=RecommendationType.NEXT)
    features = FeatureBuilder(catalog).build(
        context, scored(cand.id, PERSONAL, 1.0), datetime(2026, 8, 1, tzinfo=timezone.utc)
    )
    assert features.is_available("energyContinuity") is True
    assert features.get("energyContinuity") == pytest.approx(0.2)


def test_search_query_sets_metadata_similarity() -> None:
    track = TrackView(uuid4(), None, None, "Paranoid Android", 1997, ("rock",), (), 180000)
    catalog = CatalogSnapshot(tracks={track.id: track}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    context = RecommendationContext(
        user_id=uuid4(),
        server_id=uuid4(),
        surface=RecommendationType.SEARCH,
        query="paranoid",
    )
    features = FeatureBuilder(catalog).build(
        context, scored(track.id, PERSONAL, 1.0), datetime(2026, 8, 1, tzinfo=timezone.utc)
    )
    assert features.is_available("metadataSimilarity") is True
    assert features.get("metadataSimilarity") > 0


def test_next_surface_prefers_session_fit() -> None:
    session_item = _scored(session=0.9, taste=0.1, relevance=0.50)
    taste_item = _scored(session=0.1, taste=0.9, relevance=0.50)
    apply_surface([session_item, taste_item], RecommendationType.NEXT)
    assert session_item.relevance > taste_item.relevance


def test_search_surface_prefers_query_match() -> None:
    match = _scored(metadata=0.9, taste=0.2, relevance=0.40)
    personal = _scored(metadata=0.1, taste=0.9, relevance=0.40)
    apply_surface([match, personal], RecommendationType.SEARCH)
    assert match.relevance > personal.relevance


def test_cold_start_shifts_toward_content() -> None:
    content = _scored(metadata=0.9, cf=0.1, novelty=0.8, relevance=0.40, taste_strength=0.05)
    collab = _scored(metadata=0.1, cf=0.9, novelty=0.1, relevance=0.40, taste_strength=0.05)
    apply_cold_start([content, collab])
    assert content.relevance > collab.relevance


def _scored(
    *,
    session: float = 0.0,
    taste: float = 0.0,
    metadata: float = 0.0,
    cf: float = 0.0,
    novelty: float = 0.2,
    relevance: float,
    taste_strength: float = 0.8,
) -> ScoredCandidate:
    features = FeatureVector()
    features.set("sessionSimilarity", session)
    features.set("previousTrackSimilarity", session)
    features.set("longTermTasteSimilarity", taste)
    features.set("recentTasteSimilarity", taste)
    features.set("metadataSimilarity", metadata)
    features.set("trackCFSimilarity", cf)
    features.set("userCFSimilarity", cf)
    features.set("artistSimilarity", metadata)
    features.set("audioSimilarity", 0.0, available=False)
    features.set("novelty", novelty)
    features.set("user.tasteStrength", taste_strength)
    return ScoredCandidate(candidate=scored(uuid4(), PERSONAL, relevance), features=features, relevance=relevance)
