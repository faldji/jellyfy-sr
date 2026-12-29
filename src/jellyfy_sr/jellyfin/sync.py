"""Full and incremental Jellyfin → local projection sync."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import Album, Artist, Track, User
from jellyfy_sr.db.repositories import LibraryRepository, utcnow
from jellyfy_sr.domain.feedback import ListeningEventType
from jellyfy_sr.jellyfin.client import JellyfinClient
from jellyfy_sr.jellyfin.media import hash_file_timed, inspect_media_roots, resolve_media_path_timed
from jellyfy_sr.jellyfin.models import JellyfinItem

log = logging.getLogger(__name__)

JELLYFIN_SOURCE = "jellyfin"
LIBRARY_STAGES = ("artists", "albums", "tracks", "reconcile")
ITEM_TYPE = {
    "artists": "MusicArtist",
    "albums": "MusicAlbum",
    "tracks": "Audio",
    "reconcile": "Audio",
}
WATERMARK_OVERLAP = timedelta(seconds=2)


@dataclass
class LibraryCursor:
    mode: str
    stage: str
    start_index: int = 0
    in_progress: bool = True

    def dump(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def load(cls, raw: str | None) -> LibraryCursor | None:
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or "mode" not in data or "stage" not in data:
            return None
        return cls(
            mode=str(data["mode"]),
            stage=str(data["stage"]),
            start_index=int(data.get("start_index") or 0),
            in_progress=bool(data.get("in_progress", True)),
        )


@dataclass
class SyncReport:
    full: bool
    resumed: bool = False
    users_upserted: int = 0
    artists_upserted: int = 0
    albums_upserted: int = 0
    tracks_upserted: int = 0
    remapped: int = 0
    tombstoned: int = 0
    favorites_changed: int = 0
    playback_events: int = 0
    paths_resolved: int = 0
    media_errors: int = 0
    stages: list[str] = field(default_factory=list)


class SyncService:
    def __init__(self, session: Session, client: JellyfinClient, settings: Settings) -> None:
        self.session = session
        self.client = client
        self.settings = settings
        self.repo = LibraryRepository(session)
        self.behavior = BehaviorRepository(session)
        self.page_size = max(1, settings.sync.page_size)
        self._remap_ready: bool | None = None

    def run(self, *, full: bool = False) -> SyncReport:
        self._remap_ready = None
        info = self.client.system_info()
        server = self.repo.upsert_server(info.id, info.name)
        state = self.repo.upsert_sync_state(server.id)
        existing = LibraryCursor.load(state.library_sync_cursor)
        resume = bool(existing and existing.in_progress)
        if resume:
            cursor = existing
            assert cursor is not None
        elif full or state.last_library_sync_at is None:
            cursor = LibraryCursor(mode="full", stage="artists", start_index=0)
        else:
            cursor = LibraryCursor(mode="incremental", stage="artists", start_index=0)

        report = SyncReport(full=cursor.mode == "full", resumed=resume)
        min_date = None
        if cursor.mode == "incremental" and state.last_library_sync_at is not None:
            min_date = state.last_library_sync_at - WATERMARK_OVERLAP

        self._sync_users(server.id, report)
        state.last_user_sync_at = utcnow()
        self._save_cursor(state, cursor)
        self.session.commit()

        while cursor.in_progress:
            if cursor.stage == "reconcile":
                report.tombstoned += self._reconcile(server.id, cursor, report)
            else:
                self._sync_library_stage(server.id, cursor, min_date, report)
            self._save_cursor(state, cursor)
            self.session.commit()

        self._sync_user_library_state(server.id, report)
        state.last_playback_sync_at = utcnow()
        state.last_library_sync_at = utcnow()
        server.last_sync_at = state.last_library_sync_at
        self._save_cursor(state, cursor)
        self.session.commit()
        return report

    def _save_cursor(self, state: Any, cursor: LibraryCursor) -> None:
        state.library_sync_cursor = cursor.dump()
        state.updated_at = utcnow()

    def _sync_users(self, server_id: uuid.UUID, report: SyncReport) -> None:
        remote = self.client.list_users()
        seen = {user.id for user in remote}
        for user in remote:
            self.repo.upsert_user(server_id, user.id, user.name)
            report.users_upserted += 1
        report.tombstoned += self.repo.tombstone_missing(User, server_id, seen)
        report.stages.append("users")

    def _sync_library_stage(
        self,
        server_id: uuid.UUID,
        cursor: LibraryCursor,
        min_date: datetime | None,
        report: SyncReport,
    ) -> None:
        item_type = ITEM_TYPE[cursor.stage]
        page = self.client.page_items(
            item_type,
            start_index=cursor.start_index,
            limit=self.page_size,
            min_date=min_date if cursor.mode == "incremental" else None,
        )
        for item in page.items:
            try:
                if cursor.stage == "artists":
                    self._upsert_artist(server_id, item)
                    report.artists_upserted += 1
                elif cursor.stage == "albums":
                    self._upsert_album(server_id, item)
                    report.albums_upserted += 1
                else:
                    remapped = self._upsert_track(server_id, item)
                    report.tracks_upserted += 1
                    report.remapped += remapped
            except OSError as exc:
                log.warning("Skipping %s %s (%s): %s", cursor.stage, item.id, item.path, exc)
                report.media_errors += 1
        report.stages.append(f"{cursor.stage}:{cursor.start_index}")
        if page.done:
            self._advance_stage(cursor)
        else:
            cursor.start_index = page.next_index

    def _advance_stage(self, cursor: LibraryCursor) -> None:
        index = LIBRARY_STAGES.index(cursor.stage)
        if index + 1 >= len(LIBRARY_STAGES):
            cursor.in_progress = False
            cursor.stage = "done"
            cursor.start_index = 0
            return
        cursor.stage = LIBRARY_STAGES[index + 1]
        cursor.start_index = 0

    def _reconcile(self, server_id: uuid.UUID, cursor: LibraryCursor, report: SyncReport) -> int:
        seen_artists: set[str] = set()
        seen_albums: set[str] = set()
        seen_tracks: set[str] = set()
        for kind, bucket in (
            ("MusicArtist", seen_artists),
            ("MusicAlbum", seen_albums),
            ("Audio", seen_tracks),
        ):
            start = 0
            while True:
                page = self.client.page_item_ids(kind, start_index=start, limit=self.page_size)
                bucket.update(item.id for item in page.items)
                if page.done:
                    break
                start = page.next_index
        retired = 0
        retired += self.repo.tombstone_missing(Artist, server_id, seen_artists)
        retired += self.repo.tombstone_missing(Album, server_id, seen_albums)
        retired += self.repo.tombstone_missing(Track, server_id, seen_tracks)
        report.stages.append("reconcile")
        cursor.in_progress = False
        cursor.stage = "done"
        cursor.start_index = 0
        return retired

    def _upsert_artist(self, server_id: uuid.UUID, item: JellyfinItem) -> None:
        existing = self.repo.get_artist_by_jellyfin_id(server_id, item.id)
        self.repo.upsert_artist(
            server_id,
            item.id,
            item.name or "Unknown artist",
            genres=item.genres,
            tags=item.tags,
            # Keeps enrichment written outside the sync.
            extra_metadata={**((existing.extra_metadata or {}) if existing else {}), **_safe_metadata(item)},
        )

    def _upsert_album(self, server_id: uuid.UUID, item: JellyfinItem) -> None:
        artist_id = self._resolve_artist(server_id, _primary_artist_id(item))
        existing = self.repo.get_album_by_jellyfin_id(server_id, item.id)
        self.repo.upsert_album(
            server_id,
            item.id,
            item.name or "Unknown album",
            artist_id=artist_id,
            year=item.year,
            genres=item.genres,
            tags=item.tags,
            extra_metadata={**((existing.extra_metadata or {}) if existing else {}), **_safe_metadata(item)},
        )

    def _upsert_track(self, server_id: uuid.UUID, item: JellyfinItem) -> int:
        remapped = 0
        media_path, media_hash, extra = self._resolve_track_media(server_id, item)
        existing = self.repo.get_track_by_jellyfin_id(server_id, item.id)
        if existing is None and media_hash:
            hashed = self.repo.unique_track_by_media_hash(server_id, media_hash)
            if hashed is not None and hashed.jellyfin_id != item.id:
                self.repo.remap_track_jellyfin_id(hashed, item.id)
                remapped = 1
        artist_id = self._resolve_artist(server_id, _primary_artist_id(item))
        album_id = None
        if item.album_id:
            album = self.repo.get_album_by_jellyfin_id(server_id, item.album_id)
            album_id = album.id if album else None
        self.repo.upsert_track(
            server_id,
            item.id,
            item.name or "Unknown track",
            artist_id=artist_id,
            album_id=album_id,
            duration_ms=item.duration_ms,
            track_number=item.track_number,
            disc_number=item.disc_number,
            year=item.year,
            genres=item.genres,
            tags=item.tags,
            media_path=media_path,
            media_hash=media_hash,
            extra_metadata=extra,
        )
        return remapped

    def _resolve_artist(self, server_id: uuid.UUID, jellyfin_id: str | None) -> uuid.UUID | None:
        if not jellyfin_id:
            return None
        artist = self.repo.get_artist_by_jellyfin_id(server_id, jellyfin_id)
        return artist.id if artist else None

    def _resolve_track_media(
        self, server_id: uuid.UUID, item: JellyfinItem
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        extra = _safe_metadata(item)
        existing = self.repo.get_track_by_jellyfin_id(server_id, item.id)
        if existing is not None:
            if existing.extra_metadata:
                extra = {**existing.extra_metadata, **extra}
            return existing.media_path, existing.media_hash, extra
        # Known ids stay metadata-only. A new id is hashed only when this server
        # already has a media_hash to remap onto and the file is reachable.
        media_path, media_hash = self._hash_unknown_track(server_id, item.path)
        return media_path, media_hash, extra

    def _hash_unknown_track(self, server_id: uuid.UUID, jellyfin_path: str | None) -> tuple[str | None, str | None]:
        if self._remap_ready is False or not jellyfin_path:
            return None, None
        if self._remap_ready is None:
            if not self.repo.has_any_media_hash(server_id):
                self._remap_ready = False
                return None, None
            media = inspect_media_roots(self.settings.media.paths)
            if media.get("empty") or media.get("hung"):
                self._remap_ready = False
                return None, None
            self._remap_ready = True
        path = resolve_media_path_timed(jellyfin_path, self.settings.media.paths)
        if path is None:
            return None, None
        try:
            return str(path), hash_file_timed(path)
        except (OSError, TimeoutError):
            self._remap_ready = False
            return None, None

    def _sync_user_library_state(self, server_id: uuid.UUID, report: SyncReport) -> None:
        users = list(
            self.session.scalars(
                select(User).where(User.server_id == server_id, User.available.is_(True))
            )
        )
        for user in users:
            report.favorites_changed += self._sync_favorites(server_id, user, "Audio")
            report.favorites_changed += self._sync_favorites(server_id, user, "MusicArtist")
            report.playback_events += self._sync_played(server_id, user)

    def _sync_favorites(self, server_id: uuid.UUID, user: User, item_type: str) -> int:
        changed = 0
        start = 0
        while True:
            page = self.client.page_user_items(
                user.jellyfin_user_id,
                item_type,
                start_index=start,
                limit=self.page_size,
                favorites_only=True,
            )
            for item in page.items:
                changed += self._apply_favorite(server_id, user, item, True, collection=item_type)
            if page.done:
                break
            start = page.next_index
        return changed

    def _apply_favorite(
        self,
        server_id: uuid.UUID,
        user: User,
        item: JellyfinItem,
        is_favorite: bool,
        *,
        collection: str,
    ) -> int:
        if collection == "MusicArtist" or item.type in {"MusicArtist", "artist"}:
            artist = self.repo.get_artist_by_jellyfin_id(server_id, item.id)
            if artist is None:
                return 0
            previous = self.behavior.get_user_artist_state(user.id, artist.id)
            was = previous.is_favorite if previous else False
            self.behavior.upsert_user_artist_state(user.id, artist.id, is_favorite=is_favorite)
            if was == is_favorite:
                return 0
            return 1
        track = self.repo.get_track_by_jellyfin_id(server_id, item.id)
        if track is None:
            return 0
        previous = self.behavior.get_user_track_state(user.id, track.id)
        was = previous.is_favorite if previous else False
        self.behavior.upsert_user_track_state(user.id, track.id, is_favorite=is_favorite)
        if was == is_favorite:
            return 0
        event_type = ListeningEventType.FAVORITE if is_favorite else ListeningEventType.UNFAVORITE
        self.behavior.insert_listening_event(
            server_id=server_id,
            user_id=user.id,
            track_id=track.id,
            artist_id=track.artist_id,
            album_id=track.album_id,
            event_type=event_type,
            source=JELLYFIN_SOURCE,
            source_event_id=f"favorite:{user.jellyfin_user_id}:{item.id}:{int(is_favorite)}:{utcnow().isoformat()}",
            extra_metadata={"origin": "jellyfin-sync"},
        )
        return 1

    def _sync_played(self, server_id: uuid.UUID, user: User) -> int:
        written = 0
        start = 0
        while True:
            page = self.client.page_user_items(
                user.jellyfin_user_id,
                "Audio",
                start_index=start,
                limit=self.page_size,
                played_only=True,
            )
            for item in page.items:
                written += self._apply_playback(server_id, user, item)
            if page.done:
                break
            start = page.next_index
        return written

    def _apply_playback(self, server_id: uuid.UUID, user: User, item: JellyfinItem) -> int:
        track = self.repo.get_track_by_jellyfin_id(server_id, item.id)
        if track is None:
            return 0
        data = item.user_data
        play_count = data.play_count if data else 0
        last_played = data.last_played_at if data else None
        previous = self.behavior.get_user_track_state(user.id, track.id)
        previous_last = previous.last_played_at if previous else None
        previous_count = previous.play_count if previous else 0
        self.behavior.upsert_user_track_state(
            user.id,
            track.id,
            play_count=play_count,
            last_played_at=last_played,
        )
        # PlaybackPositionTicks is a resume point, usually 0 after a finished play.
        # Keep play_count on user state. Do not invent a listen event from it.
        if last_played is None:
            return 0
        if previous_last and previous_last >= last_played and previous_count >= play_count:
            return 0
        return 1


def _primary_artist_id(item: JellyfinItem) -> str | None:
    if item.album_artist_ids:
        return item.album_artist_ids[0]
    if item.artist_ids:
        return item.artist_ids[0]
    return None


def _safe_metadata(item: JellyfinItem) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "jellyfinType": item.type,
        "sourcePath": item.path,
    }
    if item.provider_ids:
        metadata["providerIds"] = item.provider_ids
    return metadata
