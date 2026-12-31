from __future__ import annotations

from dataclasses import replace

import pytest

from jellyfy_sr.domain.candidate import AUDIO_SIMILARITY, scored
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy import language_fit
from jellyfy_sr.policy.diversity import ScoredCandidate
from jellyfy_sr.policy.script import script_language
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


def test_tracks_without_data_are_judged_by_their_script(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 0)
    catalog, tracks, items = _setup(seed="fr")
    for name, title in {"close": "น้ำแดงน้ำส้ม", "far": "Nuit (夜)", "indie": "Δ"}.items():
        catalog.tracks[tracks[name].id] = replace(tracks[name], title=title)

    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert _titles(catalog, kept) == {"seed", "Nuit (夜)", "Δ"}


def test_language_metadata_beats_the_script(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 0)
    catalog, tracks, items = _setup(seed="fr", close="fr")
    catalog.tracks[tracks["close"].id] = replace(tracks["close"], title="น้ำแดงน้ำส้ม")

    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert "น้ำแดงน้ำส้ม" in _titles(catalog, kept)


@pytest.mark.parametrize(
    ("title", "artist", "expected"),
    [
        ("夜に駆ける", "YOASOBI", "ja"),
        ("First Love", "宇多田ヒカル", "ja"),
        ("Кино", "", "ru"),
        ("Bonne nuit, été", "Stromae", None),
        ("ＡＥＳＴＨＥＴＩＣ", "", None),
    ],
)
def test_script_language(title: str, artist: str, expected: str | None) -> None:
    assert script_language(title, artist) == expected


def test_nearly_empty_radio_is_topped_up_with_the_other_language_last(monkeypatch) -> None:
    monkeypatch.setattr(language_fit, "MIN_SAME_LANGUAGE", 3)
    catalog, tracks, items = _setup(seed="fr", close="en", far="en", indie="en")

    kept = language_fit.apply_seed_language(items, catalog, seed_track_id=tracks["seed"].id)
    assert len(kept) == 3
    assert [item.relevance for item in kept] == [0.5, -0.5, -0.5]
