from __future__ import annotations

import math
import struct
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from jellyfy_sr.candidates.audio import AudioSimilarityGenerator
from jellyfy_sr.candidates.catalog import CatalogSnapshot, TrackView, UserTrackView
from jellyfy_sr.candidates.taste import TasteGenerator
from jellyfy_sr.domain.candidate import PERSONAL, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.embeddings.audio import embed_file, needs_audio_recompute
from jellyfy_sr.embeddings.collaborative import factorize, interaction_weight
from jellyfy_sr.embeddings.metadata import embed_track
from jellyfy_sr.embeddings.taste import taste_vector
from jellyfy_sr.embeddings.vector import cosine
from jellyfy_sr.features.builder import FeatureBuilder
from jellyfy_sr.policy.diversity import ScoredCandidate, apply_diversity
from jellyfy_sr.policy.duplicates import version_key


def _sine_wav(path: Path, freq: float, *, seconds: float = 0.6, sr: int = 22050) -> Path:
    n = int(sr * seconds)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        frames = b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * index / sr))) for index in range(n)
        )
        handle.writeframes(frames)
    return path


def test_metadata_embeddings_cluster_by_genre() -> None:
    rock_a = embed_track(title="Song A", genres=["rock", "indie"], tags=[], year=2001, artist_name="Radiohead")
    rock_b = embed_track(title="Song B", genres=["rock", "indie"], tags=[], year=2003, artist_name="Radiohead")
    jazz = embed_track(title="Blue", genres=["jazz"], tags=["saxophone"], year=1959, artist_name="Coltrane")
    assert cosine(rock_a, rock_b) > cosine(rock_a, jazz)


def test_audio_same_pitch_is_closer_than_different(tmp_path: Path) -> None:
    a = embed_file(_sine_wav(tmp_path / "a.wav", 440.0))
    b = embed_file(_sine_wav(tmp_path / "b.wav", 440.0))
    c = embed_file(_sine_wav(tmp_path / "c.wav", 110.0))
    assert a is not None and b is not None and c is not None
    assert cosine(a, b) > cosine(a, c)


def test_audio_missing_file_is_unavailable(tmp_path: Path) -> None:
    assert embed_file(tmp_path / "missing.wav") is None


def test_build_audio_skips_when_mount_hung(monkeypatch) -> None:
    from jellyfy_sr.config import Settings
    from jellyfy_sr.embeddings import pipeline
    from jellyfy_sr.embeddings.pipeline import EmbeddingReport, JobCancelled

    class FakeTrack:
        def __init__(self) -> None:
            self.id = uuid4()
            self.title = "Zoo"
            self.jellyfin_id = "jf-1"
            self.media_path = "/Media/Music/Zoo.flac"
            self.media_hash = None
            self.extra_metadata = {}

    monkeypatch.setattr(pipeline, "existing_track_embeddings", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": True})
    report = EmbeddingReport()
    ticks: list[dict] = []
    pipeline._build_audio(
        object(),
        Settings(),
        [FakeTrack()],
        report,
        full=False,
        limit=None,
        on_progress=ticks.append,
        should_stop=lambda: False,
    )
    assert report.audio_unavailable == 1
    assert any("skipped audio" in err for err in report.errors)
    assert ticks
    assert ticks[-1]["phase"] == "audio"


def test_build_audio_skips_existing_without_resolving(monkeypatch) -> None:
    from jellyfy_sr.config import Settings
    from jellyfy_sr.embeddings import pipeline
    from jellyfy_sr.embeddings.pipeline import EmbeddingReport

    track_id = uuid4()

    class FakeTrack:
        id = track_id
        title = "Zoo"
        jellyfin_id = "jf-1"
        media_path = "/Media/Music/Zoo.flac"
        media_hash = "abc"
        extra_metadata = {"audioEmbedHash": "abc", "audioEmbedModel": "jellyfy-audio:v1"}

    class Existing:
        created_at = None

    resolved = []
    monkeypatch.setattr(pipeline, "existing_track_embeddings", lambda *args, **kwargs: {track_id: Existing()})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": False})
    monkeypatch.setattr(pipeline, "resolve_media_path_timed", lambda *args, **kwargs: resolved.append(1))
    report = EmbeddingReport()
    pipeline._build_audio(object(), Settings(), [FakeTrack()], report, full=False, limit=None)
    assert report.audio_skipped == 1
    assert resolved == []


def test_build_audio_stops_when_asked(monkeypatch) -> None:
    from jellyfy_sr.config import Settings
    from jellyfy_sr.embeddings import pipeline
    from jellyfy_sr.embeddings.pipeline import EmbeddingReport, JobCancelled

    class FakeTrack:
        def __init__(self) -> None:
            self.id = uuid4()
            self.title = "Zoo"
            self.jellyfin_id = "jf-1"
            self.media_path = None
            self.media_hash = None
            self.extra_metadata = {}

    monkeypatch.setattr(pipeline, "existing_track_embeddings", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "inspect_media_roots", lambda _paths: {"empty": False, "hung": False})
    report = EmbeddingReport()
    try:
        pipeline._build_audio(
            object(),
            Settings(),
            [FakeTrack()],
            report,
            full=False,
            limit=None,
            should_stop=lambda: True,
        )
        raised = False
    except JobCancelled:
        raised = True
    assert raised is True


def test_audio_recompute_uses_media_hash() -> None:
    model = "jellyfy-audio:v1"
    assert needs_audio_recompute({}, "abc", model_id=model) is True
    assert needs_audio_recompute({"audioEmbedHash": "abc", "audioEmbedModel": model}, "abc", model_id=model) is False
    assert needs_audio_recompute({"audioEmbedHash": "old", "audioEmbedModel": model}, "abc", model_id=model) is True


def test_collaborative_svd_places_co_listeners_together() -> None:
    t1, t2, t3 = uuid4(), uuid4(), uuid4()
    u1, u2, u3 = uuid4(), uuid4(), uuid4()
    users, tracks = factorize(
        {
            u1: {t1: 2.0, t2: 2.0},
            u2: {t1: 2.0, t2: 1.5},
            u3: {t3: 2.0},
        },
        dims=8,
    )
    assert cosine(users[u1], users[u2]) > cosine(users[u1], users[u3])
    assert cosine(tracks[t1], tracks[t2]) > cosine(tracks[t1], tracks[t3])


def test_taste_recent_window_ignores_older_tracks() -> None:
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    t_old, t_new = uuid4(), uuid4()
    embeddings = {
        t_old: embed_track(title="Old", genres=["jazz"], tags=[], year=1960, artist_name="A"),
        t_new: embed_track(title="New", genres=["metal"], tags=[], year=2020, artist_name="B"),
    }
    states = [
        (t_old, 3.0, now - timedelta(days=400)),
        (t_new, 3.0, now),
    ]
    recent = taste_vector(states, embeddings, recent_n=1)
    long = taste_vector(states, embeddings)
    assert recent is not None and long is not None
    assert cosine(recent, embeddings[t_new]) > cosine(recent, embeddings[t_old])
    assert cosine(long, embeddings[t_old]) > cosine(recent, embeddings[t_old])


def test_feature_builder_taste_ignores_future_plays() -> None:
    user = uuid4()
    rock = embed_track(title="X", genres=["rock"], tags=[], year=2000, artist_name="A")
    jazz = embed_track(title="Y", genres=["jazz"], tags=[], year=1960, artist_name="B")
    heard = TrackView(uuid4(), None, None, "Heard", 2000, ("rock",), (), 180000)
    candidate = TrackView(uuid4(), None, None, "Cand", 2001, ("rock",), (), 180000)
    future = datetime(2026, 8, 20, tzinfo=timezone.utc)
    as_of = datetime(2026, 8, 1, tzinfo=timezone.utc)
    catalog = CatalogSnapshot(
        tracks={heard.id: heard, candidate.id: candidate},
        artists={},
        user_tracks={heard.id: UserTrackView(user, heard.id, True, 20, future, 99999)},
        user_artists={},
        all_user_tracks={user: {heard.id: UserTrackView(user, heard.id, True, 20, future, 99999)}},
        metadata_embeddings={heard.id: tuple(float(x) for x in rock), candidate.id: tuple(float(x) for x in jazz)},
        track_taste_embeddings={heard.id: tuple(float(x) for x in rock), candidate.id: tuple(float(x) for x in jazz)},
    )
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)
    features = FeatureBuilder(catalog).build(context, scored(candidate.id, PERSONAL, 1.0), as_of)
    assert features.is_available("longTermTasteSimilarity") is False
    assert features.get("userTrack.playCount") == 0.0


def test_audio_generator_empty_without_embeddings() -> None:
    track = TrackView(uuid4(), None, None, "X", None, (), (), None)
    catalog = CatalogSnapshot(tracks={track.id: track}, artists={}, user_tracks={}, user_artists={}, all_user_tracks={})
    context = RecommendationContext(
        user_id=uuid4(), server_id=uuid4(), surface=RecommendationType.HOME, seed_track_id=track.id
    )
    assert AudioSimilarityGenerator().generate(context, 10, catalog) == []


def test_taste_generator_uses_embeddings() -> None:
    user = uuid4()
    seed = TrackView(uuid4(), None, None, "Seed", 2000, ("rock",), (), 180000)
    near = TrackView(uuid4(), None, None, "Near", 2001, ("rock",), (), 180000)
    far = TrackView(uuid4(), None, None, "Far", 1960, ("jazz",), (), 180000)
    taste = tuple(float(x) for x in embed_track(title="Seed", genres=["rock"], tags=[], year=2000, artist_name="A"))
    near_v = tuple(float(x) for x in embed_track(title="Near", genres=["rock"], tags=[], year=2001, artist_name="A"))
    far_v = tuple(float(x) for x in embed_track(title="Far", genres=["jazz"], tags=[], year=1960, artist_name="B"))
    catalog = CatalogSnapshot(
        tracks={seed.id: seed, near.id: near, far.id: far},
        artists={},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
        user_taste=taste,
        track_taste_embeddings={seed.id: taste, near.id: near_v, far.id: far_v},
    )
    context = RecommendationContext(user_id=user, server_id=uuid4(), surface=RecommendationType.HOME)
    ranked = TasteGenerator().generate(context, 10, catalog)
    ids = [item.track_id for item in ranked]
    assert near.id in ids
    if far.id in ids:
        assert ids.index(near.id) < ids.index(far.id)
    assert ranked[0].track_id in {seed.id, near.id}


def test_version_duplicates_are_penalized() -> None:
    artist = uuid4()
    original = TrackView(uuid4(), artist, None, "Karma Police", 1997, ("rock",), (), 260000)
    remaster = TrackView(uuid4(), artist, None, "Karma Police (Remaster)", 1997, ("rock",), (), 261000)
    other = TrackView(uuid4(), artist, None, "Creep", 1992, ("rock",), (), 238000)
    catalog = CatalogSnapshot(
        tracks={original.id: original, remaster.id: remaster, other.id: other},
        artists={},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
    )
    assert version_key(original) == version_key(remaster)
    from jellyfy_sr.features.vector import FeatureVector

    items = [
        ScoredCandidate(candidate=scored(original.id, PERSONAL, 1.0), features=FeatureVector(), relevance=0.90),
        ScoredCandidate(candidate=scored(remaster.id, PERSONAL, 1.0), features=FeatureVector(), relevance=0.89),
        ScoredCandidate(candidate=scored(other.id, PERSONAL, 1.0), features=FeatureVector(), relevance=0.80),
    ]
    ordered = apply_diversity(items, catalog)
    assert [item.candidate.track_id for item in ordered][1] == other.id


def test_short_plays_are_downweighted() -> None:
    assert interaction_weight(is_favorite=False, play_count=4, total_play_ms=2000) < interaction_weight(
        is_favorite=False, play_count=4, total_play_ms=180000
    )
