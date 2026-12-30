from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

from jellyfy_sr.candidates.artist import ArtistSimilarityGenerator
from jellyfy_sr.candidates.audio import AudioSimilarityGenerator
from jellyfy_sr.candidates.catalog import ArtistView, CatalogSnapshot, TrackView
from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, RecommendationContext, scored
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy import album_radio
from jellyfy_sr.policy.diversity import ScoredCandidate

ALBUM = uuid4()


def _library():
    """A French rap album, one close rapper, one far rapper, one close indie band."""
    artists = {
        name: ArtistView(id=uuid4(), name=name, genres=genres, tags=())
        for name, genres in (
            ("seed", ("Trap",)),
            ("close", ("Hip-Hop",)),
            ("far", ("Rap",)),
            ("indie", ("Indie",)),
        )
    }
    vectors = {"seed": (0.9, 1.0, 0.0), "close": (0.9, 0.9, 0.1), "far": (0.9, -1.0, 0.0), "indie": (0.9, 0.9, 0.0)}
    tracks, embeddings = {}, {}
    for name, artist in artists.items():
        track = TrackView(
            id=uuid4(),
            artist_id=artist.id,
            album_id=ALBUM if name == "seed" else uuid4(),
            title=name,
            year=2020,
            genres=(),
            tags=(),
            duration_ms=180000,
        )
        tracks[name] = track
        embeddings[track.id] = vectors[name]
    catalog = CatalogSnapshot(
        tracks={t.id: t for t in tracks.values()},
        artists={a.id: a for a in artists.values()},
        user_tracks={},
        user_artists={},
        all_user_tracks={},
        audio_embeddings=embeddings,
    )
    return catalog, tracks


def _context(current) -> RecommendationContext:
    return RecommendationContext(
        user_id=uuid4(),
        server_id=uuid4(),
        surface=RecommendationType.ALBUM_RADIO,
        seed_album_id=ALBUM,
        current_track_id=current,
    )


def test_extension_is_seeded_by_the_album_not_the_current_track() -> None:
    catalog, tracks = _library()
    context = _context(tracks["far"].id)

    audio = AudioSimilarityGenerator().generate(context, 10, catalog)
    assert [c.track_id for c in audio][:2] == [tracks["seed"].id, tracks["indie"].id]
    assert tracks["far"].id not in {c.track_id for c in audio}

    similar = ArtistSimilarityGenerator().generate(context, 10, catalog)
    assert tracks["far"].id not in {c.track_id for c in similar if c.source_scores["artist_similarity"] == 0.7}


def test_album_radio_drops_unrelated_tracks(monkeypatch) -> None:
    catalog, tracks = _library()
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 0)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    assert {catalog.tracks[i.candidate.track_id].title for i in kept} == {"seed", "close"}


def test_album_radio_keeps_to_the_language_of_the_album(monkeypatch) -> None:
    catalog, tracks = _library()
    tracks["seed"] = replace(tracks["seed"], language="fr")
    tracks["close"] = replace(tracks["close"], language="en")
    catalog.tracks.update({t.id: t for t in tracks.values()})
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 0)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    assert {catalog.tracks[i.candidate.track_id].title for i in kept} == {"seed"}

    # A short queue still fills, with the other language ranked last.
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 4)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    assert min(kept, key=lambda i: i.relevance).candidate.track_id == tracks["close"].id


def test_album_radio_uses_country_when_there_are_no_lyrics(monkeypatch) -> None:
    catalog, tracks = _library()
    tracks["seed"] = replace(tracks["seed"], language="fr")
    catalog.tracks[tracks["seed"].id] = tracks["seed"]
    for name, country in (("seed", "FR"), ("close", "US")):
        artist = catalog.artists[tracks[name].artist_id]
        catalog.artists[artist.id] = replace(artist, country=country)
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 0)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    assert {catalog.tracks[i.candidate.track_id].title for i in kept} == {"seed"}


def test_album_without_lyrics_takes_the_artist_country_language(monkeypatch) -> None:
    catalog, tracks = _library()
    tracks["close"] = replace(tracks["close"], language="fr")
    catalog.tracks[tracks["close"].id] = tracks["close"]
    artist = catalog.artists[tracks["seed"].artist_id]
    catalog.artists[artist.id] = replace(artist, country="US")
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 0)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    assert {catalog.tracks[i.candidate.track_id].title for i in kept} == {"seed"}


def test_album_radio_keeps_the_queue_going(monkeypatch) -> None:
    catalog, tracks = _library()
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    monkeypatch.setattr(album_radio, "MIN_RESULTS", 3)
    kept = album_radio.apply_album_radio(items, ALBUM, catalog)
    # Tops up with a same-genre rapper before the off-genre band.
    assert [catalog.tracks[i.candidate.track_id].title for i in kept][2] == "far"
