from __future__ import annotations

from dataclasses import replace

from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, scored
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy import language_fit
from jellyfy_sr.policy.diversity import ScoredCandidate
from tests.test_album_radio import _library


def _setup(**languages: str):
    catalog, tracks = _library()
    for name, language in languages.items():
        tracks[name] = replace(tracks[name], language=language)
        catalog.tracks[tracks[name].id] = tracks[name]
    items = [
        ScoredCandidate(scored(track.id, AUDIO_SIMILARITY, 0.9), FeatureVector(), relevance=0.5)
        for track in tracks.values()
    ]
    return catalog, tracks, items


def _titles(catalog, kept):
    return {catalog.tracks[item.candidate.track_id].title for item in kept}


def test_track_and_artist_radio_keep_the_seed_language(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 0)
    catalog, tracks, items = _setup(seed="fr", close="en", far="fr")

    # "indie" has no language data and stays.
    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert _titles(catalog, kept) == {"seed", "far", "indie"}
    kept = language_fit.apply_seed_language(items, catalog, seed_artist_id=tracks["close"].artist_id)
    assert _titles(catalog, kept) == {"close", "indie"}


def test_seed_without_language_data_filters_nothing(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 0)
    catalog, tracks, items = _setup(close="en", far="fr")

    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert len(kept) == 4


def test_nearly_empty_radio_is_topped_up_with_the_other_language_last(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 3)
    catalog, tracks, items = _setup(seed="fr", close="en", far="en", indie="en")

    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert len(kept) == 3
    assert [item.relevance for item in kept] == [0.5, -0.5, -0.5]
