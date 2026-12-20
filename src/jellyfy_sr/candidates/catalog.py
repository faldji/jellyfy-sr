"""Read-only snapshot of library and behavior used by all generators."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import (
    Artist,
    ListeningEvent,
    Track,
    TrackEmbedding,
    UserArtistState,
    UserEmbedding,
    UserTrackState,
)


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


@dataclass(frozen=True)
class ArtistView:
    id: uuid.UUID
    name: str
    genres: tuple[str, ...]
    tags: tuple[str, ...]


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
    session_track_ids: list[uuid.UUID] = field(default_factory=list)
    audio_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)
    metadata_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)
    collaborative_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)
    user_taste: tuple[float, ...] | None = None
    user_recent_taste: tuple[float, ...] | None = None
    user_cf: tuple[float, ...] | None = None
    track_taste_embeddings: dict[uuid.UUID, tuple[float, ...]] = field(default_factory=dict)

    def tracks_for_artist(self, artist_id: uuid.UUID) -> list[TrackView]:
        return [track for track in self.tracks.values() if track.artist_id == artist_id]

    def tracks_for_album(self, album_id: uuid.UUID) -> list[TrackView]:
        return [track for track in self.tracks.values() if track.album_id == album_id]


def load_catalog(session: Session, *, server_id: uuid.UUID, user_id: uuid.UUID, session_id: uuid.UUID | None) -> CatalogSnapshot:
    tracks = {
        row.id: TrackView(
            id=row.id,
            artist_id=row.artist_id,
            album_id=row.album_id,
            title=row.title,
            year=row.year,
            genres=tuple(row.genres or ()),
            tags=tuple(row.tags or ()),
            duration_ms=row.duration_ms,
        )
        for row in session.scalars(select(Track).where(Track.server_id == server_id, Track.available.is_(True)))
    }
    artists = {
        row.id: ArtistView(
            id=row.id,
            name=row.name,
            genres=tuple(row.genres or ()),
            tags=tuple(row.tags or ()),
        )
        for row in session.scalars(select(Artist).where(Artist.server_id == server_id, Artist.available.is_(True)))
    }
    user_tracks = {
        row.track_id: UserTrackView(
            user_id=row.user_id,
            track_id=row.track_id,
            is_favorite=row.is_favorite,
            play_count=row.play_count,
            last_played_at=row.last_played_at,
            total_play_ms=row.total_play_ms,
        )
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
        if row.track_id not in tracks:
            continue
        view = UserTrackView(
            user_id=row.user_id,
            track_id=row.track_id,
            is_favorite=row.is_favorite,
            play_count=row.play_count,
            last_played_at=row.last_played_at,
            total_play_ms=row.total_play_ms,
        )
        all_user_tracks.setdefault(row.user_id, {})[row.track_id] = view

    session_track_ids: list[uuid.UUID] = []
    if session_id is not None:
        rows = session.scalars(
            select(ListeningEvent.track_id)
            .where(ListeningEvent.session_id == session_id)
            .order_by(ListeningEvent.occurred_at.desc())
        )
        seen: set[uuid.UUID] = set()
        for track_id in rows:
            if track_id in tracks and track_id not in seen:
                session_track_ids.append(track_id)
                seen.add(track_id)

    audio_embeddings = _latest_embeddings(session, "audio", set(tracks))
    metadata_embeddings = _latest_embeddings(session, "metadata", set(tracks))
    collaborative_embeddings = _latest_embeddings(session, "collaborative", set(tracks))
    user_taste = _latest_user_embedding(session, user_id, "long_term_taste")
    user_recent_taste = _latest_user_embedding(session, user_id, "recent_taste")
    user_cf = _latest_user_embedding(session, user_id, "collaborative")
    if user_taste is None:
        user_taste = user_recent_taste

    return CatalogSnapshot(
        tracks=tracks,
        artists=artists,
        user_tracks=user_tracks,
        user_artists=user_artists,
        all_user_tracks=all_user_tracks,
        session_track_ids=session_track_ids,
        audio_embeddings=audio_embeddings,
        metadata_embeddings=metadata_embeddings,
        collaborative_embeddings=collaborative_embeddings,
        user_taste=user_taste,
        user_recent_taste=user_recent_taste,
        user_cf=user_cf,
        track_taste_embeddings=metadata_embeddings,
    )


def _latest_embeddings(session: Session, embedding_type: str, track_ids: set[uuid.UUID]) -> dict[uuid.UUID, tuple[float, ...]]:
    if not track_ids:
        return {}
    rows = session.scalars(
        select(TrackEmbedding)
        .where(
            TrackEmbedding.embedding_type == embedding_type,
            TrackEmbedding.track_id.in_(track_ids),
            TrackEmbedding.embedding.is_not(None),
        )
        .order_by(TrackEmbedding.created_at.desc())
    )
    out: dict[uuid.UUID, tuple[float, ...]] = {}
    for row in rows:
        if row.track_id not in out and row.embedding is not None:
            out[row.track_id] = tuple(float(value) for value in row.embedding)
    return out


def _latest_user_embedding(session: Session, user_id: uuid.UUID, embedding_type: str) -> tuple[float, ...] | None:
    row = session.scalar(
        select(UserEmbedding)
        .where(
            UserEmbedding.user_id == user_id,
            UserEmbedding.embedding_type == embedding_type,
            UserEmbedding.embedding.is_not(None),
        )
        .order_by(UserEmbedding.created_at.desc())
    )
    if row is None or row.embedding is None:
        return None
    return tuple(float(value) for value in row.embedding)


def cosine(left: tuple[float, ...] | list[float], right: tuple[float, ...] | list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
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
        if not part:
            continue
        for raw in part.lower().replace("/", " ").replace("-", " ").split():
            cleaned = "".join(char for char in raw if char.isalnum())
            if len(cleaned) > 1:
                tokens.add(cleaned)
    return tokens
