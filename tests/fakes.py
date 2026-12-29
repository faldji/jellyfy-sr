from __future__ import annotations

from datetime import datetime, timezone

from jellyfy_sr.jellyfin.models import ItemPage, JellyfinItem, JellyfinUser, SystemInfo, UserData


class FakeJellyfinClient:
    def __init__(
        self,
        *,
        server_id: str = "jf-server",
        server_name: str = "Home",
        users: list[JellyfinUser] | None = None,
        artists: list[JellyfinItem] | None = None,
        albums: list[JellyfinItem] | None = None,
        tracks: list[JellyfinItem] | None = None,
        fail_on_page_call: int | None = None,
    ) -> None:
        self.server_id = server_id
        self.server_name = server_name
        self.users = users or []
        self.catalog = {
            "MusicArtist": list(artists or []),
            "MusicAlbum": list(albums or []),
            "Audio": list(tracks or []),
        }
        self.page_calls: list[tuple[str, int, datetime | None]] = []
        self.fail_on_page_call = fail_on_page_call

    def system_info(self) -> SystemInfo:
        return SystemInfo(id=self.server_id, name=self.server_name)

    def list_users(self) -> list[JellyfinUser]:
        return list(self.users)

    def page_items(
        self,
        item_type: str,
        *,
        start_index: int,
        limit: int,
        min_date: datetime | None = None,
    ) -> ItemPage:
        self.page_calls.append((item_type, start_index, min_date))
        if self.fail_on_page_call is not None and len(self.page_calls) >= self.fail_on_page_call:
            raise RuntimeError("simulated interrupt")
        items = self._filtered(item_type, min_date)
        slice_ = items[start_index : start_index + limit]
        return ItemPage(items=slice_, start_index=start_index, total=len(items))

    def page_item_ids(self, item_type: str, *, start_index: int, limit: int) -> ItemPage:
        items = self.catalog.get(item_type, [])
        slice_ = items[start_index : start_index + limit]
        return ItemPage(items=slice_, start_index=start_index, total=len(items))

    def page_user_items(
        self,
        user_id: str,
        item_type: str,
        *,
        start_index: int,
        limit: int,
        favorites_only: bool = False,
        played_only: bool = False,
    ) -> ItemPage:
        items = []
        for item in self.catalog.get(item_type, []):
            data = item.user_data
            if favorites_only and not (data and data.is_favorite):
                continue
            if played_only and not (data and (data.played or data.play_count or data.last_played_at)):
                continue
            items.append(item)
        slice_ = items[start_index : start_index + limit]
        return ItemPage(items=slice_, start_index=start_index, total=len(items))

    def _filtered(self, item_type: str, min_date: datetime | None) -> list[JellyfinItem]:
        items = list(self.catalog.get(item_type, []))
        if min_date is None:
            return items
        return [item for item in items if item.date_modified is None or item.date_modified >= min_date]


def sample_library(prefix: str = "x") -> dict:
    artist = JellyfinItem(id=f"{prefix}-artist", name="Radiohead", type="MusicArtist", genres=["rock"])
    album = JellyfinItem(
        id=f"{prefix}-album",
        name="OK Computer",
        type="MusicAlbum",
        year=1997,
        album_artist_ids=[artist.id],
    )
    track = JellyfinItem(
        id=f"{prefix}-track",
        name="Paranoid Android",
        type="Audio",
        duration_ms=383000,
        track_number=2,
        album_id=album.id,
        artist_ids=[artist.id],
        album_artist_ids=[artist.id],
        user_data=UserData(
            is_favorite=True,
            play_count=4,
            last_played_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        ),
    )
    return {
        "users": [JellyfinUser(id=f"{prefix}-user", name="alice")],
        "artists": [artist],
        "albums": [album],
        "tracks": [track],
    }
