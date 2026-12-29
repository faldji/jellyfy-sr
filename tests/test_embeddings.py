from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from jellyfy_sr.candidates.audio import AudioSimilarityGenerator, _temporal_weights
from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView, UserTrackView
from jellyfy_sr.candidates.metadata import MetadataGenerator, metadata_similarity_signals
from jellyfy_sr.candidates.taste import TasteGenerator
from jellyfy_sr.config import EmbeddingSettings, Settings
from jellyfy_sr.domain.candidate import PERSONAL, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.embeddings import pipeline
from jellyfy_sr.embeddings.audio import (
    _read_soundfile_windows,
    _resample,
    _window_start_frames,
    embed_file,
)
from jellyfy_sr.embeddings.metadata import embed_track, metadata_source_hash
from jellyfy_sr.embeddings.store import finite_vector
from jellyfy_sr.embeddings.taste import state_weight, taste_vector
from jellyfy_sr.embeddings.vector import cosine
from jellyfy_sr.features.builder import FeatureBuilder
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.diversity import ScoredCandidate, apply_diversity
from jellyfy_sr.policy.duplicates import version_key


def _catalog(*tracks: TrackView, **kwargs) -> CatalogSnapshot:
    values = {"artists": {}, "user_tracks": {}, "user_artists": {}, "all_user_tracks": {}}
    values.update(kwargs)
    return CatalogSnapshot(tracks={track.id: track for track in tracks}, **values)


def _track(title: str, *genres: str) -> TrackView:
    return TrackView(uuid4(), None, None, title, None, genres, (), None)


def _vector(genre: str, artist: str) -> tuple[float, ...]:
    return tuple(float(x) for x in embed_track(title=genre, genres=[genre], tags=[], year=2000, artist_name=artist))


def test_metadata_embeddings_cluster_by_genre() -> None:
    rock_a = embed_track(title="Song A", genres=["rock", "indie"], tags=[], year=2001, artist_name="Radiohead")
    rock_b = embed_track(title="Song B", genres=["rock", "indie"], tags=[], year=2003, artist_name="Radiohead")
    jazz = embed_track(title="Blue", genres=["jazz"], tags=["saxophone"], year=1959, artist_name="Coltrane")
    assert cosine(rock_a, rock_b) > cosine(rock_a, jazz)


def test_metadata_source_hash_includes_related_artist_and_album_fields() -> None:
    source = {
        "title": "Song A",
        "genres": ["rock"],
        "tags": [],
        "year": 2001,
        "artist_name": "Artist",
        "artist_genres": ["indie"],
        "album_name": "Album",
    }
    baseline = metadata_source_hash(**source)

    assert metadata_source_hash(**{**source, "artist_genres": ["jazz"]}) != baseline
    assert metadata_source_hash(**{**source, "album_name": "New Album"}) != baseline
    assert metadata_source_hash(**{**source, "genres": ["rock"]}) == baseline


def test_stored_vectors_must_be_finite_and_match_the_dimensions() -> None:
    assert finite_vector([1.0, 2.0], 2) == (1.0, 2.0)
    assert finite_vector([], None) is None
    assert finite_vector([1.0], 2) is None
    assert finite_vector([1.0, float("nan")]) is None


def test_clap_rejects_unpinned_revisions_and_cropped_windows() -> None:
    with pytest.raises(ValueError, match="40-character"):
        EmbeddingSettings(audio_revision="main")
    with pytest.raises(ValueError, match="10"):
        EmbeddingSettings(audio_seconds=30)


def test_band_limited_resampling_suppresses_frequencies_above_nyquist() -> None:
    source_rate = 44100
    time = np.arange(source_rate, dtype=np.float64) / source_rate
    high = _resample(np.sin(2 * np.pi * 18000 * time), source_rate, 22050)
    low = _resample(np.sin(2 * np.pi * 5000 * time), source_rate, 22050)
    assert np.sqrt(np.mean(high**2)) < np.sqrt(np.mean(low**2)) * 0.01


def test_windows_are_spread_across_the_track(tmp_path: Path) -> None:
    import soundfile as sf

    sample_rate = 22050
    time = np.arange(sample_rate * 8, dtype=np.float64) / sample_rate
    samples = np.where(time < 4, np.sin(2 * np.pi * 440 * time), np.sin(2 * np.pi * 3000 * time))
    path = tmp_path / "multi-window.wav"
    sf.write(path, samples, sample_rate)

    assert _window_start_frames(sample_rate * 8, sample_rate, 2, 3) == [0, sample_rate * 3, sample_rate * 6]
    clips = _read_soundfile_windows(path, sample_rate, 2, 3)
    assert len(clips) == 3
    assert np.argmax(np.abs(np.fft.rfft(clips[0]))) != np.argmax(np.abs(np.fft.rfft(clips[-1])))


def test_undecodable_audio_returns_none_without_loading_the_model(tmp_path: Path) -> None:
    settings = EmbeddingSettings()
    assert embed_file(tmp_path / "missing.wav", model_name=settings.audio_model, revision=settings.audio_revision) is None


class _Track:
    def __init__(self, media_hash: str | None = None) -> None:
        self.id = uuid4()
        self.title = "Zoo"
        self.jellyfin_id = "jf-1"
        self.media_path = "/Media/Music/Zoo.flac"
        self.media_hash = media_hash
        self.extra_metadata = {}


def _build_audio(tracks, report, **kwargs) -> None:
    class Session:
        def commit(self) -> None:
            pass

    values = {"full": False, "limit": None, "on_progress": None, "should_stop": None}
    values.update(kwargs)
    pipeline._build_audio(Session(), Settings(), tracks, report, **values)


def test_build_audio_skips_when_mount_hung(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "track_embeddings", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": True})
    report = pipeline.EmbeddingReport()
    ticks: list[dict] = []

    _build_audio([_Track()], report, on_progress=ticks.append)

    assert report.audio_unavailable == 1
    assert any("skipped audio" in error for error in report.errors)
    assert ticks[-1]["phase"] == "audio"


def test_build_audio_skips_current_vectors_without_resolving(monkeypatch) -> None:
    track = _Track("abc")
    resolved = []
    monkeypatch.setattr(pipeline, "track_embeddings", lambda *args, **kwargs: {track.id: (0.0,)})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": False})
    monkeypatch.setattr(pipeline, "resolve_media_path_timed", lambda *args, **kwargs: resolved.append(1))
    report = pipeline.EmbeddingReport()

    _build_audio([track], report)

    assert report.audio_skipped == 1
    assert resolved == []


def test_build_audio_stops_when_asked(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "track_embeddings", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": False})

    with pytest.raises(pipeline.JobCancelled):
        _build_audio([_Track()], pipeline.EmbeddingReport(), should_stop=lambda: True)


def test_taste_recent_window_ignores_older_tracks() -> None:
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    t_old, t_new = uuid4(), uuid4()
    embeddings = {t_old: _vector("jazz", "A"), t_new: _vector("metal", "B")}
    states = [(t_old, 3.0, now - timedelta(days=400)), (t_new, 3.0, now)]

    recent = taste_vector(states, embeddings, recent_n=1)
    long = taste_vector(states, embeddings)

    assert cosine(recent, embeddings[t_new]) > cosine(recent, embeddings[t_old])
    assert cosine(long, embeddings[t_old]) > cosine(recent, embeddings[t_old])


def test_short_plays_are_downweighted() -> None:
    short = state_weight(is_favorite=False, play_count=4, total_play_ms=2000)
    assert short < state_weight(is_favorite=False, play_count=4, total_play_ms=180000)


def test_feature_builder_taste_ignores_future_plays() -> None:
    user = uuid4()
    heard, candidate = _track("Heard", "rock"), _track("Cand", "rock")
    future = datetime(2026, 8, 20, tzinfo=timezone.utc)
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    state = UserTrackView(user, heard.id, True, 20, future, 99999)
    catalog = _catalog(
        heard,
        candidate,
        user_tracks={heard.id: state},
        all_user_tracks={user: {heard.id: state}},
        metadata_embeddings={heard.id: _vector("rock", "A"), candidate.id: _vector("jazz", "B")},
    )
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)

    features = FeatureBuilder(catalog).build(context, scored(candidate.id, PERSONAL, 1.0), as_of)

    assert features.is_available("longTermTasteSimilarity") is False
    assert features.get("userTrack.playCount") == 0.0


def test_feature_builder_uses_configured_recent_taste_window() -> None:
    user = uuid4()
    old, recent, candidate = _track("Old"), _track("Recent"), _track("Candidate")
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    catalog = _catalog(
        old,
        recent,
        candidate,
        user_tracks={
            old.id: UserTrackView(user, old.id, False, 1, as_of - timedelta(days=30), 60_000),
            recent.id: UserTrackView(user, recent.id, False, 1, as_of - timedelta(days=1), 60_000),
        },
        recent_taste_window=1,
        metadata_embeddings={old.id: (1.0, 0.0), recent.id: (0.0, 1.0), candidate.id: (0.0, 1.0)},
    )
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)

    features = FeatureBuilder(catalog).build(context, scored(candidate.id, PERSONAL, 1.0), as_of)

    assert features.get("recentTasteSimilarity") > features.get("longTermTasteSimilarity")


def test_audio_generator_empty_without_embeddings() -> None:
    track = _track("X")
    context = RecommendationContext(
        user_id=uuid4(), server_id=uuid4(), surface=RecommendationType.HOME, seed_track_id=track.id
    )
    assert AudioSimilarityGenerator().generate(context, 10, _catalog(track)) == []


def test_taste_generator_retrieves_from_recent_and_long_term_profiles() -> None:
    long_term, recent = _track("Long"), _track("Recent")
    catalog = _catalog(
        long_term,
        recent,
        user_taste=(1.0, 0.0),
        user_recent_taste=(0.0, 1.0),
        metadata_embeddings={long_term.id: (0.8, 0.6), recent.id: (0.0, 1.0)},
    )
    context = RecommendationContext(user_id=uuid4(), server_id=uuid4(), surface=RecommendationType.HOME)

    ranked = TasteGenerator().generate(context, 10, catalog)

    assert ranked[0].track_id == recent.id


def test_missing_audio_timestamps_follow_configured_policy() -> None:
    missing_id, known_id = uuid4(), uuid4()
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    catalog = _catalog(
        user_tracks={known_id: UserTrackView(uuid4(), known_id, False, 1, now - timedelta(days=10), 0)},
        audio_as_of=now,
        audio_recency_half_life_days=10.0,
    )

    assert _temporal_weights([missing_id, known_id], [1.0, 1.0], catalog) == pytest.approx([1.0, 0.5])
    catalog.audio_missing_timestamp_policy = "neutral"
    assert _temporal_weights([missing_id, known_id], [1.0, 1.0], catalog) == pytest.approx([1.0, 1.0])
    catalog.audio_missing_timestamp_policy = "oldest"
    assert _temporal_weights([missing_id, known_id], [1.0, 1.0], catalog) == pytest.approx([0.5, 1.0])
    assert _temporal_weights([known_id], [-2.0], catalog) == [0.0]


def test_empty_metadata_does_not_create_similarity_or_candidates() -> None:
    seed, candidate = _track(""), _track("!!")
    catalog = _catalog(seed, candidate)
    assert all(value == 0.0 for value in metadata_similarity_signals(seed, candidate, catalog).values())

    context = RecommendationContext(uuid4(), uuid4(), RecommendationType.TRACK_RADIO, seed_track_id=seed.id)
    assert MetadataGenerator().generate(context, 10, catalog) == []


def test_version_duplicates_are_penalized() -> None:
    artist = uuid4()
    original = TrackView(uuid4(), artist, None, "Karma Police", 1997, ("rock",), (), 260000)
    remaster = TrackView(uuid4(), artist, None, "Karma Police (Remaster)", 1997, ("rock",), (), 261000)
    other = TrackView(uuid4(), artist, None, "Creep", 1992, ("rock",), (), 238000)
    assert version_key(original) == version_key(remaster)

    items = [
        ScoredCandidate(candidate=scored(track.id, PERSONAL, 1.0), features=FeatureVector(), relevance=relevance)
        for track, relevance in ((original, 0.90), (remaster, 0.89), (other, 0.80))
    ]
    ordered = apply_diversity(items, _catalog(original, remaster, other))

    assert ordered[1].candidate.track_id == other.id
