from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from jellyfy_sr.candidates.audio import AudioSimilarityGenerator
from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView, normalize_labels
from jellyfy_sr.candidates.session import SessionGenerator
from jellyfy_sr.domain.candidate import Candidate, RecommendationContext
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.diversity import ScoredCandidate
from jellyfy_sr.policy.fatigue import apply_fatigue


def _track(artist_id, genre: str) -> TrackView:
    return TrackView(uuid4(), artist_id, None, "t", None, (genre,), (), None)


def test_genre_spellings_compare_equal() -> None:
    assert normalize_labels(["Hip-Hop", "hip hop", "Hip_Hop", " "]) == ("hip hop",)


def test_artist_radio_follows_the_seed_artist_not_recent_listening() -> None:
    seed_artist, other = uuid4(), uuid4()
    seed_a, seed_b = _track(seed_artist, "jazz"), _track(seed_artist, "jazz")
    near, listened, far = _track(other, "jazz"), _track(other, "metal"), _track(other, "metal")
    catalog = CatalogSnapshot(
        tracks={item.id: item for item in (seed_a, seed_b, near, listened, far)},
        artists={},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
        session_track_ids=[listened.id],
        audio_embeddings={
            seed_a.id: (1.0, 0.0),
            seed_b.id: (0.9, 0.1),
            near.id: (0.95, 0.05),
            listened.id: (0.0, 1.0),
            far.id: (0.05, 1.0),
        },
    )
    context = RecommendationContext(
        user_id=uuid4(),
        server_id=uuid4(),
        surface=RecommendationType.ARTIST_RADIO,
        seed_artist_id=seed_artist,
    )

    for generator in (AudioSimilarityGenerator(), SessionGenerator()):
        scores = {
            item.track_id: item.source_scores[generator.name]
            for item in generator.generate(context, 10, catalog)
        }
        assert {seed_a.id, seed_b.id} <= set(scores)
        assert scores[near.id] > scores.get(far.id, 0.0)


def test_recently_shown_tracks_drop_and_recover_with_time() -> None:
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    shown, fresh = uuid4(), uuid4()

    def scores(showings) -> list[float]:
        items = [
            ScoredCandidate(candidate=Candidate(track_id=key), features=FeatureVector(), relevance=0.5)
            for key in (shown, fresh)
        ]
        apply_fatigue(items, showings, now=now, penalty=0.12, half_life_hours=6)
        return [item.relevance for item in items]

    just_now = scores([(shown, now)])
    last_week = scores([(shown, now - timedelta(days=7))])

    assert just_now[0] < just_now[1] == 0.5
    assert just_now[0] < last_week[0] < 0.5 + 1e-9
    assert scores([(shown, now)] * 30)[0] == 0.5 - 0.12
