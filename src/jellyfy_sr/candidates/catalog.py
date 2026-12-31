"""Read-only snapshot of library and behavior used by all generators."""

from __future__ import annotations

import math
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from operator import mul

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.config import EmbeddingSettings
from jellyfy_sr.db.models import (
    Album,
    Artist,
    ListeningEvent,
    Track,
    UserArtistState,
    UserTrackState,
)
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.embeddings.audio import CLAP_DIMS
from jellyfy_sr.embeddings.store import (
    AUDIO,
    LONG_TERM_TASTE,
    METADATA,
    RECENT_TASTE,
    track_embeddings,
    user_embedding,
)
from jellyfy_sr.jellyfin.enrichment import external_tags


def normalize_labels(values) -> tuple[str, ...]:
    """Make spellings like "Hip-Hop" and "hip hop" compare equal."""
    cleaned = (" ".join(value.casefold().replace("-", " ").replace("_", " ").split()) for value in values or ())
    return tuple(dict.fromkeys(value for value in cleaned if value))


def main_language(languages: list[str]) -> str | None:
    """The language of at least 60% of these songs, if any."""
    if not languages:
        return None
    best, count = Counter(languages).most_common(1)[0]
    return best if count / len(languages) >= 0.6 else None


@dataclass(frozen=True)
class TrackView:
    id: uuid.UUID
    artist_id: uuid.UUID | None
    album_id: uuid.UUID | None
    title: str
    year: int | None
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    duration_ms: int | None
    language: str | None = None


@dataclass(frozen=True)
class ArtistView:
    id: uuid.UUID
    name: str
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    language: str | None = None
    country: str | None = None


@dataclass(frozen=True)
class UserTrackView:
    user_id: uuid.UUID
    track_id: uuid.UUID
    is_favorite: bool
    play_count: int
    last_played_at: datetime | None
    total_play_ms: int


@dataclass(frozen=True)
class UserArtistView:
    user_id: uuid.UUID
    artist_id: uuid.UUID
    is_favorite: bool
    play_count: int
    last_played_at: datetime | None


@dataclass
class CatalogSnapshot:
    tracks: dict[uuid.UUID, TrackView]
    artists: dict[uuid.UUID, ArtistView]
    user_tracks: dict[uuid.UUID, UserTrackView]
    user_artists: dict[uuid.UUID, UserArtistView]
    all_user_tracks: dict[uuid.UUID, dict[uuid.UUID, UserTrackView]]
    recent_taste_window: int | None = 50
    session_track_ids: list[uuid.UUID] = field(default_factory=list)
    audio_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)
    metadata_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)
    user_taste: tuple[float, ...] | None = None
    user_recent_taste: tuple[float, ...] | None = None
    audio_aggregation: str = "max"
    audio_recency_half_life_days: float = 30.0
    audio_missing_timestamp_policy: str = "recent"
    audio_as_of: datetime | None = None
    long_taste_half_life_days: float = 180.0
    recent_taste_half_life_days: float = 14.0

    def tracks_for_artist(self, artist_id: uuid.UUID) -> list[TrackView]:
        return [track for track in self.tracks.values() if track.artist_id == artist_id]

    def tracks_for_album(self, album_id: uuid.UUID) -> list[TrackView]:
        return [track for track in self.tracks.values() if track.album_id == album_id]

    def radio_seed_ids(self, artist_id: uuid.UUID | None, album_id: uuid.UUID | None) -> list[uuid.UUID]:
        """Tracks standing for an artist or album seed, the user's most played first."""
        if album_id:
            tracks = self.tracks_for_album(album_id)
        elif artist_id:
            tracks = self.tracks_for_artist(artist_id)
        else:
            return []

        def key(track: TrackView) -> tuple[bool, int, str]:
            state = self.user_tracks.get(track.id)
            return (
                not (state and state.is_favorite),
                -(state.play_count if state else 0),
                str(track.id),
            )

        return [track.id for track in sorted(tracks, key=key)[:8]]


def _user_track_view(row: UserTrackState) -> UserTrackView:
    return UserTrackView(
        user_id=row.user_id,
        track_id=row.track_id,
        is_favorite=row.is_favorite,
        play_count=row.play_count,
        last_played_at=row.last_played_at,
        total_play_ms=row.total_play_ms,
    )


def load_catalog(
    session: Session,
    *,
    server_id: uuid.UUID,
    user_id: uuid.UUID,
    session_id: uuid.UUID | None,
    embedding_settings: EmbeddingSettings | None = None,
    as_of: datetime | None = None,
) -> CatalogSnapshot:
    # embeddings.metadata imports tokenize from this module.
    from jellyfy_sr.embeddings.metadata import (
        METADATA_DIMS,
        METADATA_MODEL,
        METADATA_VERSION,
        metadata_source_hashes,
    )

    embedding_settings = embedding_settings or EmbeddingSettings()
    track_rows = list(
        session.scalars(select(Track).where(Track.server_id == server_id, Track.available.is_(True)))
    )
    artist_rows = list(
        session.scalars(select(Artist).where(Artist.server_id == server_id, Artist.available.is_(True)))
    )
    album_rows = list(
        session.scalars(select(Album).where(Album.server_id == server_id, Album.available.is_(True)))
    )
    album_tags = {row.id: external_tags(row.extra_metadata) for row in album_rows}
    artist_tags = {row.id: external_tags(row.extra_metadata) for row in artist_rows}
    tracks = {
        row.id: TrackView(
            id=row.id,
            artist_id=row.artist_id,
            album_id=row.album_id,
            title=row.title,
            year=row.year,
            genres=normalize_labels(row.genres),
            # Album tags describe a track best; the artist's are the fallback.
            tags=normalize_labels(
                [*(row.tags or ()), *(album_tags.get(row.album_id) or artist_tags.get(row.artist_id) or ())]
            ),
            duration_ms=row.duration_ms,
            language=(row.extra_metadata or {}).get("language"),
        )
        for row in track_rows
    }
    spoken: dict[uuid.UUID, list[str]] = {}
    for track in tracks.values():
        if track.artist_id and track.language:
            spoken.setdefault(track.artist_id, []).append(track.language)
    artists = {
        row.id: ArtistView(
            id=row.id,
            name=row.name,
            genres=normalize_labels(row.genres),
            tags=normalize_labels([*(row.tags or ()), *artist_tags[row.id]]),
            language=main_language(spoken.get(row.id, [])),
            country=(row.extra_metadata or {}).get("country"),
        )
        for row in artist_rows
    }
    user_tracks = {
        row.track_id: _user_track_view(row)
        for row in session.scalars(select(UserTrackState).where(UserTrackState.user_id == user_id))
        if row.track_id in tracks
    }
    user_artists = {
        row.artist_id: UserArtistView(
            user_id=row.user_id,
            artist_id=row.artist_id,
            is_favorite=row.is_favorite,
            play_count=row.play_count,
            last_played_at=row.last_played_at,
        )
        for row in session.scalars(select(UserArtistState).where(UserArtistState.user_id == user_id))
        if row.artist_id in artists
    }
    all_user_tracks: dict[uuid.UUID, dict[uuid.UUID, UserTrackView]] = {}
    server_track_ids = select(Track.id).where(Track.server_id == server_id)
    for row in session.scalars(select(UserTrackState).where(UserTrackState.track_id.in_(server_track_ids))):
        if row.track_id in tracks:
            all_user_tracks.setdefault(row.user_id, {})[row.track_id] = _user_track_view(row)

    session_track_ids: list[uuid.UUID] = []
    if session_id is not None:
        session_events = select(ListeningEvent.track_id).where(
            ListeningEvent.session_id == session_id
        )
        if as_of is not None:
            session_events = session_events.where(ListeningEvent.occurred_at <= as_of)
        rows = session.scalars(session_events.order_by(ListeningEvent.occurred_at.desc()))
        session_track_ids = list(dict.fromkeys(track_id for track_id in rows if track_id in tracks))

    audio_embeddings = track_embeddings(
        session,
        kind=AUDIO,
        model_name=embedding_settings.audio_model,
        model_version=embedding_settings.audio_revision,
        source_hashes={row.id: row.media_hash for row in track_rows},
        dimensions=CLAP_DIMS,
    )
    metadata_embeddings = track_embeddings(
        session,
        kind=METADATA,
        model_name=METADATA_MODEL,
        model_version=METADATA_VERSION,
        source_hashes=metadata_source_hashes(
            track_rows,
            {row.id: row for row in artist_rows},
            {row.id: row for row in album_rows},
        ),
        dimensions=METADATA_DIMS,
    )
    taste = {
        kind: user_embedding(
            session,
            user_id,
            kind=kind,
            model_name=METADATA_MODEL,
            model_version=METADATA_VERSION,
            dimensions=METADATA_DIMS,
        )
        for kind in (LONG_TERM_TASTE, RECENT_TASTE)
    }

    return CatalogSnapshot(
        tracks=tracks,
        artists=artists,
        user_tracks=user_tracks,
        user_artists=user_artists,
        all_user_tracks=all_user_tracks,
        recent_taste_window=embedding_settings.recent_window,
        session_track_ids=session_track_ids,
        audio_embeddings=audio_embeddings,
        metadata_embeddings=metadata_embeddings,
        user_taste=taste[LONG_TERM_TASTE] or taste[RECENT_TASTE],
        user_recent_taste=taste[RECENT_TASTE],
        audio_aggregation=embedding_settings.audio_aggregation,
        audio_recency_half_life_days=embedding_settings.audio_recency_half_life_days,
        audio_missing_timestamp_policy=embedding_settings.audio_missing_timestamp_policy,
        audio_as_of=as_of or utcnow(),
        long_taste_half_life_days=embedding_settings.long_taste_half_life_days,
        recent_taste_half_life_days=embedding_settings.recent_taste_half_life_days,
    )


def cosine(left: tuple[float, ...] | list[float], right: tuple[float, ...] | list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    # map(mul) keeps the same products and summation as a generator, without its per-element overhead.
    dot = sum(map(mul, left, right))
    norm_l = math.sqrt(sum(map(mul, left, left)))
    norm_r = math.sqrt(sum(map(mul, right, right)))
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return dot / (norm_l * norm_r)


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def tokenize(*parts: str | None) -> set[str]:
    tokens: set[str] = set()
    for part in parts:
        if part:
            tokens |= _part_tokens(part)
    return tokens


# Library strings repeat across tracks and requests.
@lru_cache(maxsize=65536)
def _part_tokens(part: str) -> frozenset[str]:
    words = part.lower().replace("/", " ").replace("-", " ").split()
    cleaned = ("".join(char for char in word if char.isalnum()) for word in words)
    return frozenset(word for word in cleaned if len(word) > 1)
