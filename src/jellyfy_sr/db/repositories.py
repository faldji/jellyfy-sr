"""Persistence helpers for canonical library entities."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import Album, Artist, Server, SyncState, Track, User


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def tombstone(entity: User | Artist | Album | Track, when: datetime | None = None) -> None:
    entity.available = False
    entity.retired_at = when or utcnow()


def revive(entity: User | Artist | Album | Track) -> None:
    entity.available = True
    entity.retired_at = None


def _provided(fields: dict[Any, Any]) -> dict[Any, Any]:
    """Drop keys whose value is None so omitted upsert fields are left unchanged."""
    return {key: value for key, value in fields.items() if value is not None}


class LibraryRepository:
    """Upsert library rows on (server_id, jellyfin_id). Never hard-delete them."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _returning_one(self, stmt):
        return self.session.scalars(stmt.execution_options(populate_existing=True)).one()

    def upsert_server(self, jellyfin_server_id: str, name: str) -> Server:
        stmt = (
            insert(Server)
            .values(jellyfin_server_id=jellyfin_server_id, name=name)
            .on_conflict_do_update(
                index_elements=[Server.jellyfin_server_id],
                set_={"name": name},
            )
            .returning(Server)
        )
        return self._returning_one(stmt)

    def get_server_by_jellyfin_id(self, jellyfin_server_id: str) -> Server | None:
        return self.session.scalar(
            select(Server).where(Server.jellyfin_server_id == jellyfin_server_id)
        )

    def upsert_user(self, server_id: uuid.UUID, jellyfin_user_id: str, name: str = "") -> User:
        updates = {
            User.last_seen_at: utcnow(),
            User.available: True,
            User.retired_at: None,
        }
        if name:
            updates[User.name] = name
        stmt = (
            insert(User)
            .values(server_id=server_id, jellyfin_user_id=jellyfin_user_id, name=name)
            .on_conflict_do_update(constraint="users_server_jellyfin_id_key", set_=updates)
            .returning(User)
        )
        return self._returning_one(stmt)

    def upsert_artist(
        self,
        server_id: uuid.UUID,
        jellyfin_id: str,
        name: str,
        *,
        genres: list[str] | None = None,
        tags: list[str] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Artist:
        now = utcnow()
        payload = extra_metadata or {}
        stmt = (
            insert(Artist)
            .values(
                {
                    Artist.server_id: server_id,
                    Artist.jellyfin_id: jellyfin_id,
                    Artist.name: name,
                    Artist.genres: genres or [],
                    Artist.tags: tags or [],
                    Artist.extra_metadata: payload,
                    Artist.updated_at: now,
                }
            )
            .on_conflict_do_update(
                constraint="artists_server_jellyfin_id_key",
                set_={
                    Artist.name: name,
                    Artist.updated_at: now,
                    Artist.available: True,
                    Artist.retired_at: None,
                    **_provided(
                        {
                            Artist.genres: genres,
                            Artist.tags: tags,
                            Artist.extra_metadata: extra_metadata,
                        }
                    ),
                },
            )
            .returning(Artist)
        )
        return self._returning_one(stmt)

    def upsert_album(
        self,
        server_id: uuid.UUID,
        jellyfin_id: str,
        name: str,
        *,
        artist_id: uuid.UUID | None = None,
        year: int | None = None,
        genres: list[str] | None = None,
        tags: list[str] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Album:
        now = utcnow()
        payload = extra_metadata or {}
        stmt = (
            insert(Album)
            .values(
                {
                    Album.server_id: server_id,
                    Album.jellyfin_id: jellyfin_id,
                    Album.artist_id: artist_id,
                    Album.name: name,
                    Album.year: year,
                    Album.genres: genres or [],
                    Album.tags: tags or [],
                    Album.extra_metadata: payload,
                    Album.updated_at: now,
                }
            )
            .on_conflict_do_update(
                constraint="albums_server_jellyfin_id_key",
                set_={
                    Album.name: name,
                    Album.updated_at: now,
                    Album.available: True,
                    Album.retired_at: None,
                    **_provided(
                        {
                            Album.artist_id: artist_id,
                            Album.year: year,
                            Album.genres: genres,
                            Album.tags: tags,
                            Album.extra_metadata: extra_metadata,
                        }
                    ),
                },
            )
            .returning(Album)
        )
        return self._returning_one(stmt)

    def upsert_track(
        self,
        server_id: uuid.UUID,
        jellyfin_id: str,
        title: str,
        *,
        artist_id: uuid.UUID | None = None,
        album_id: uuid.UUID | None = None,
        duration_ms: int | None = None,
        track_number: int | None = None,
        disc_number: int | None = None,
        year: int | None = None,
        genres: list[str] | None = None,
        tags: list[str] | None = None,
        media_path: str | None = None,
        media_hash: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Track:
        now = utcnow()
        payload = extra_metadata or {}
        stmt = (
            insert(Track)
            .values(
                {
                    Track.server_id: server_id,
                    Track.jellyfin_id: jellyfin_id,
                    Track.artist_id: artist_id,
                    Track.album_id: album_id,
                    Track.title: title,
                    Track.duration_ms: duration_ms,
                    Track.track_number: track_number,
                    Track.disc_number: disc_number,
                    Track.year: year,
                    Track.genres: genres or [],
                    Track.tags: tags or [],
                    Track.media_path: media_path,
                    Track.media_hash: media_hash,
                    Track.extra_metadata: payload,
                    Track.updated_at: now,
                }
            )
            .on_conflict_do_update(
                constraint="tracks_server_jellyfin_id_key",
                set_={
                    Track.title: title,
                    Track.updated_at: now,
                    Track.available: True,
                    Track.retired_at: None,
                    **_provided(
                        {
                            Track.artist_id: artist_id,
                            Track.album_id: album_id,
                            Track.duration_ms: duration_ms,
                            Track.track_number: track_number,
                            Track.disc_number: disc_number,
                            Track.year: year,
                            Track.genres: genres,
                            Track.tags: tags,
                            Track.media_path: media_path,
                            Track.media_hash: media_hash,
                            Track.extra_metadata: extra_metadata,
                        }
                    ),
                },
            )
            .returning(Track)
        )
        return self._returning_one(stmt)

    def tombstone_track(self, track: Track) -> Track:
        tombstone(track)
        self.session.add(track)
        return track

    def revive_track(self, track: Track) -> Track:
        revive(track)
        self.session.add(track)
        return track

    def get_track_by_jellyfin_id(self, server_id: uuid.UUID, jellyfin_id: str) -> Track | None:
        return self.session.scalar(
            select(Track).where(
                Track.server_id == server_id,
                Track.jellyfin_id == jellyfin_id,
            )
        )

    def get_track_by_media_hash(self, server_id: uuid.UUID, media_hash: str) -> Track | None:
        return self.session.scalar(
            select(Track).where(
                Track.server_id == server_id,
                Track.media_hash == media_hash,
            )
        )

    def has_any_media_hash(self, server_id: uuid.UUID) -> bool:
        found = self.session.scalar(
            select(Track.id)
            .where(Track.server_id == server_id, Track.media_hash.is_not(None))
            .limit(1)
        )
        return found is not None

    def unique_track_by_media_hash(self, server_id: uuid.UUID, media_hash: str) -> Track | None:
        rows = list(
            self.session.scalars(
                select(Track)
                .where(Track.server_id == server_id, Track.media_hash == media_hash)
                .limit(2)
            )
        )
        if len(rows) != 1:
            return None
        return rows[0]

    def get_artist_by_jellyfin_id(self, server_id: uuid.UUID, jellyfin_id: str) -> Artist | None:
        return self.session.scalar(
            select(Artist).where(Artist.server_id == server_id, Artist.jellyfin_id == jellyfin_id)
        )

    def get_album_by_jellyfin_id(self, server_id: uuid.UUID, jellyfin_id: str) -> Album | None:
        return self.session.scalar(
            select(Album).where(Album.server_id == server_id, Album.jellyfin_id == jellyfin_id)
        )

    def get_user_by_jellyfin_id(self, server_id: uuid.UUID, jellyfin_user_id: str) -> User | None:
        return self.session.scalar(
            select(User).where(
                User.server_id == server_id,
                User.jellyfin_user_id == jellyfin_user_id,
            )
        )

    def remap_track_jellyfin_id(self, track: Track, new_jellyfin_id: str) -> Track:
        existing = self.get_track_by_jellyfin_id(track.server_id, new_jellyfin_id)
        if existing is not None and existing.id != track.id:
            return existing
        track.jellyfin_id = new_jellyfin_id
        revive(track)
        self.session.add(track)
        self.session.flush()
        return track

    def available_external_ids(self, model: type[User | Artist | Album | Track], server_id: uuid.UUID) -> set[str]:
        column = User.jellyfin_user_id if model is User else model.jellyfin_id  # type: ignore[attr-defined]
        rows = self.session.scalars(
            select(column).where(model.server_id == server_id, model.available.is_(True))
        )
        return {str(value) for value in rows}

    def tombstone_missing(
        self,
        model: type[User | Artist | Album | Track],
        server_id: uuid.UUID,
        seen_ids: set[str],
    ) -> int:
        column = User.jellyfin_user_id if model is User else model.jellyfin_id  # type: ignore[attr-defined]
        rows = list(
            self.session.scalars(
                select(model).where(model.server_id == server_id, model.available.is_(True))
            )
        )
        retired = 0
        for row in rows:
            external_id = str(getattr(row, column.key))
            if external_id not in seen_ids:
                tombstone(row)
                retired += 1
        return retired

    def get_sync_state(self, server_id: uuid.UUID) -> SyncState | None:
        return self.session.get(SyncState, server_id)

    def upsert_sync_state(self, server_id: uuid.UUID) -> SyncState:
        existing = self.get_sync_state(server_id)
        if existing is not None:
            return existing
        state = SyncState(server_id=server_id)
        self.session.add(state)
        self.session.flush()
        return state
