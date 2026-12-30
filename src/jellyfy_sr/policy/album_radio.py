"""Album radio only: keep the queue close to the seed album."""

from __future__ import annotations

import uuid

from jellyfy_sr.candidates.album_similarity import centered_similarities, seed_artist_ids
from jellyfy_sr.candidates.catalog import CatalogSnapshot
from jellyfy_sr.policy.diversity import ScoredCandidate

RELATEDNESS_WEIGHT = 0.5
SEED_ARTIST_BONUS = 0.2
# Below this many related tracks, the closest of the rest keep the queue going.
MIN_RESULTS = 30

_HIP_HOP = "hip hop"


def apply_album_radio(
    items: list[ScoredCandidate], album_id: uuid.UUID, catalog: CatalogSnapshot
) -> list[ScoredCandidate]:
    """Boost by relatedness and drop unrelated tracks."""
    similarity = centered_similarities(album_id, catalog)
    by_artist: dict[uuid.UUID, list[float]] = {}
    for track_id, value in similarity.items():
        artist_id = catalog.tracks[track_id].artist_id
        if artist_id:
            by_artist.setdefault(artist_id, []).append(value)
    seeds = set(seed_artist_ids(album_id, catalog))
    seed_genres: set[str] = set()
    for track in catalog.tracks_for_album(album_id):
        seed_genres |= _genres(track, catalog)

    related: list[ScoredCandidate] = []
    rest: list[tuple[bool, float, ScoredCandidate]] = []
    for item in items:
        track = catalog.tracks[item.candidate.track_id]
        # The whole artist is a steadier signal than one track, so weigh both.
        values = [similarity[track.id]] if track.id in similarity else []
        artist_values = by_artist.get(track.artist_id) if track.artist_id else None
        if artist_values:
            values.append(sum(artist_values) / len(artist_values))
        closeness = sum(values) / len(values) if values else None
        genres = _genres(track, catalog)
        genre_fits = not seed_genres or not genres or bool(seed_genres & genres)
        item.relevance += RELATEDNESS_WEIGHT * (closeness or 0.0)
        if track.artist_id in seeds or track.album_id == album_id:
            item.relevance += SEED_ARTIST_BONUS
            related.append(item)
        elif genre_fits and (not similarity or (closeness is not None and closeness > 0)):
            related.append(item)
        else:
            rest.append((genre_fits, closeness or 0.0, item))
        item.final = item.relevance

    if len(related) < MIN_RESULTS:
        rest.sort(key=lambda entry: entry[:2], reverse=True)
        related.extend(item for _fits, _closeness, item in rest[: MIN_RESULTS - len(related)])
    return related


def _genres(track, catalog: CatalogSnapshot) -> set[str]:
    artist = catalog.artists.get(track.artist_id) if track.artist_id else None
    values = [*(track.genres or ()), *((artist.genres or ()) if artist else ())]
    normalized = set()
    for value in values:
        text = value.casefold().replace("-", " ").strip()
        words = text.split()
        hip_hop = any(word in words for word in ("rap", "trap", "drill")) or _HIP_HOP in text
        normalized.add(_HIP_HOP if hip_hop else text)
    return normalized
