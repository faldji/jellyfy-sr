"""Deterministic hashed metadata embeddings (genres, tags, title, artist, year)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

import numpy as np

from jellyfy_sr.candidates.catalog import tokenize
from jellyfy_sr.embeddings.vector import l2_normalize

METADATA_MODEL = "jellyfy-metadata"
METADATA_VERSION = "v1"
METADATA_DIMS = 64


def metadata_source_hashes(tracks, artists: dict, albums: dict) -> dict:
    """Hash per track of everything its metadata vector is built from."""
    hashes = {}
    for track in tracks:
        artist = artists.get(track.artist_id) if track.artist_id else None
        album = albums.get(track.album_id) if track.album_id else None
        hashes[track.id] = metadata_source_hash(
            title=track.title,
            genres=track.genres or (),
            tags=track.tags or (),
            year=track.year,
            artist_name=artist.name if artist else None,
            artist_genres=artist.genres or () if artist else (),
            album_name=album.name if album else None,
        )
    return hashes


def metadata_source_hash(
    *,
    title: str,
    genres: Iterable[str],
    tags: Iterable[str],
    year: int | None,
    artist_name: str | None,
    artist_genres: Iterable[str] = (),
    album_name: str | None = None,
) -> str:
    source = {
        "title": title,
        "genres": sorted(genres),
        "tags": sorted(tags),
        "year": year,
        "artist_name": artist_name,
        "artist_genres": sorted(artist_genres),
        "album_name": album_name,
    }
    encoded = json.dumps(source, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hash_token(token: str, dims: int) -> tuple[int, float]:
    digest = hashlib.md5(token.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dims
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


def embed_tokens(tokens: Iterable[str], *, dims: int = METADATA_DIMS) -> np.ndarray:
    vector = np.zeros(dims, dtype=np.float64)
    for token in tokens:
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        index, sign = _hash_token(cleaned, dims)
        vector[index] += sign
    return l2_normalize(vector)


def track_tokens(
    *,
    title: str,
    genres: Iterable[str],
    tags: Iterable[str],
    year: int | None,
    artist_name: str | None,
    artist_genres: Iterable[str] = (),
    album_name: str | None = None,
) -> list[str]:
    tokens: list[str] = []
    for genre in genres:
        tokens.append(f"genre:{genre.lower()}")
    for tag in tags:
        tokens.append(f"tag:{tag.lower()}")
    for genre in artist_genres:
        tokens.append(f"agenre:{genre.lower()}")
    if artist_name:
        tokens.append(f"artist:{artist_name.lower()}")
    if album_name:
        tokens.append(f"album:{album_name.lower()}")
    if year:
        tokens.append(f"year:{year}")
        tokens.append(f"decade:{(year // 10) * 10}")
    for word in tokenize(title, artist_name or "", album_name or ""):
        tokens.append(f"word:{word}")
    return tokens


def embed_track(
    *,
    title: str,
    genres: Iterable[str],
    tags: Iterable[str],
    year: int | None,
    artist_name: str | None = None,
    artist_genres: Iterable[str] = (),
    album_name: str | None = None,
    dims: int = METADATA_DIMS,
) -> np.ndarray:
    return embed_tokens(
        track_tokens(
            title=title,
            genres=genres,
            tags=tags,
            year=year,
            artist_name=artist_name,
            artist_genres=artist_genres,
            album_name=album_name,
        ),
        dims=dims,
    )
