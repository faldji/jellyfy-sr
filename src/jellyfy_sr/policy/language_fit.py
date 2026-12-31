"""Keep radios in the language of their seed."""

from __future__ import annotations

import uuid
from collections.abc import Iterable

from jellyfy_sr.candidates.catalog import ArtistView, CatalogSnapshot, TrackView, main_language
from jellyfy_sr.policy.diversity import ScoredCandidate
from jellyfy_sr.policy.script import script_language

OTHER_LANGUAGE_PENALTY = 1.0
# Track and artist radios stay short rather than switch language; below this the queue could stall.
MIN_SAME_LANGUAGE = 10

# Only countries whose music is overwhelmingly in one language.
_COUNTRY_LANGUAGE = {
    "US": "en", "GB": "en", "AU": "en", "JM": "en",
    "FR": "fr", "DE": "de", "IT": "it", "ES": "es",
}


def seed_language(
    tracks: Iterable[TrackView], artists: list[ArtistView]
) -> tuple[str | None, set[str]]:
    """The seed's language and countries. A seed without lyrics takes its artist's."""
    tracks = list(tracks)
    countries = {a.country for a in artists} - {None}
    language = (
        main_language([t.language for t in tracks if t.language])
        or main_language([a.language for a in artists if a.language])
        or main_language([_COUNTRY_LANGUAGE[c] for c in countries if c in _COUNTRY_LANGUAGE])
    )
    if not language and not countries:
        name = artists[0].name if artists else ""
        guesses = [script_language(t.title, name) for t in tracks]
        language = main_language([g for g in guesses if g])
    return language, countries


def language_fits(
    track: TrackView, language: str | None, countries: set[str], catalog: CatalogSnapshot
) -> bool:
    """Unknown fits. Without lyrics, the artist's usual language and then country stand in."""
    if not language:
        return True
    artist = catalog.artists.get(track.artist_id) if track.artist_id else None
    spoken = track.language or (artist.language if artist else None)
    if spoken:
        return spoken == language
    if artist and artist.country:
        return not countries or artist.country in countries
    written = script_language(track.title, artist.name if artist else "")
    # Chinese characters alone may just as well be Japanese.
    return written in (None, language) or (written == "zh" and language == "ja")


def apply_seed_language(
    items: list[ScoredCandidate],
    catalog: CatalogSnapshot,
    *,
    seed_track_id: uuid.UUID | None = None,
    seed_artist_id: uuid.UUID | None = None,
) -> list[ScoredCandidate]:
    """Drop other-language tracks from a track or artist radio. The seed artist always stays."""
    if seed_track_id:
        track = catalog.tracks.get(seed_track_id)
        tracks = [track] if track else []
        artist_id = track.artist_id if track else None
    else:
        artist_id = seed_artist_id
        tracks = [t for t in catalog.tracks.values() if t.artist_id == artist_id] if artist_id else []
    artist = catalog.artists.get(artist_id) if artist_id else None
    language, countries = seed_language(tracks, [artist] if artist else [])

    fitting: list[ScoredCandidate] = []
    others: list[ScoredCandidate] = []
    for item in items:
        candidate = catalog.tracks[item.candidate.track_id]
        same_artist = artist_id is not None and candidate.artist_id == artist_id
        if same_artist or language_fits(candidate, language, countries, catalog):
            fitting.append(item)
        else:
            others.append(item)

    if len(fitting) < MIN_SAME_LANGUAGE:
        others.sort(key=lambda item: item.relevance, reverse=True)
        for item in others[: MIN_SAME_LANGUAGE - len(fitting)]:
            # Sorts behind everything in the seed's language.
            item.relevance -= OTHER_LANGUAGE_PENALTY
            item.final = item.relevance
            fitting.append(item)
    return fitting
