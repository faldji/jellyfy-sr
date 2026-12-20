from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView, UserTrackView
from jellyfy_sr.domain.candidate import PERSONAL, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.builder import FeatureBuilder


def test_feature_builder_ignores_plays_after_as_of() -> None:
    user = uuid4()
    track = TrackView(uuid4(), None, None, "X", 2000, ("rock",), (), 180000)
    future = datetime(2026, 8, 20, tzinfo=timezone.utc)
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    catalog = CatalogSnapshot(
        tracks={track.id: track},
        artists={},
        user_tracks={
            track.id: UserTrackView(user, track.id, True, 30, future, 99999),
        },
        user_artists={},
        all_user_tracks={
            user: {track.id: UserTrackView(user, track.id, True, 30, future, 99999)},
        },
    )
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)
    features = FeatureBuilder(catalog).build(context, scored(track.id, PERSONAL, 1.0), as_of)
    assert features.get("userTrack.playCount") == 0.0
    assert features.get("userTrack.favorite") == 0.0
    assert features.get("track.globalPlayCount") == 0.0


def test_audio_unavailable_flag() -> None:
    user = uuid4()
    track = TrackView(uuid4(), None, None, "X", None, (), (), None)
    catalog = CatalogSnapshot(tracks={track.id: track}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)
    features = FeatureBuilder(catalog).build(
        context, scored(track.id, PERSONAL, 1.0), datetime(2026, 8, 1, tzinfo=timezone.utc)
    )
    assert features.is_available("audioSimilarity") is False
    assert features.get("audioSimilarity") == 0.0
    assert features.is_available("fromPersonal") is True


def test_as_of_request_helper_matches_requested_at() -> None:
    from types import SimpleNamespace

    from jellyfy_sr.training.dataset import as_of_for_request

    when = datetime(2026, 8, 1, tzinfo=timezone.utc)
    assert as_of_for_request(SimpleNamespace(requested_at=when)) == when
