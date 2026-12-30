"""Normalized Jellyfin DTOs used by sync. Public IDs stay Jellyfin IDs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


def camelize(value: object) -> object:
    if isinstance(value, list):
        return [camelize(item) for item in value]
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, child in value.items():
            mapped = key[0].lower() + key[1:] if key and key[0].isupper() else key
            out[mapped] = camelize(child)
        return out
    return value


def ticks_to_ms(ticks: int | None) -> int | None:
    if ticks is None:
        return None
    return int(ticks / 10_000)


def parse_jellyfin_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


@dataclass(frozen=True)
class SystemInfo:
    id: str
    name: str


@dataclass(frozen=True)
class JellyfinUser:
    id: str
    name: str


@dataclass(frozen=True)
class UserData:
    is_favorite: bool = False
    play_count: int = 0
    last_played_at: datetime | None = None
    playback_position_ms: int | None = None
    played: bool = False


@dataclass
class JellyfinItem:
    id: str
    name: str
    type: str
    path: str | None = None
    genres: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    year: int | None = None
    duration_ms: int | None = None
    track_number: int | None = None
    disc_number: int | None = None
    album_id: str | None = None
    artist_ids: list[str] = field(default_factory=list)
    album_artist_ids: list[str] = field(default_factory=list)
    provider_ids: dict[str, str] = field(default_factory=dict)
    date_modified: datetime | None = None
    user_data: UserData | None = None
    has_lyrics: bool = False
    production_locations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ItemPage:
    items: list[JellyfinItem]
    start_index: int
    total: int

    @property
    def next_index(self) -> int:
        return self.start_index + len(self.items)

    @property
    def done(self) -> bool:
        if self.total >= 0:
            return self.next_index >= self.total
        return len(self.items) == 0


def parse_system_info(payload: object) -> SystemInfo:
    data = camelize(payload)
    if not isinstance(data, dict) or not data.get("id"):
        raise ValueError("Jellyfin /System/Info is missing Id")
    return SystemInfo(id=str(data["id"]), name=str(data.get("serverName") or data.get("name") or "Jellyfin"))


def parse_users(payload: object) -> list[JellyfinUser]:
    data = camelize(payload)
    rows = data if isinstance(data, list) else []
    users: list[JellyfinUser] = []
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            users.append(JellyfinUser(id=str(row["id"]), name=str(row.get("name") or "")))
    return users


def _named_ids(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    ids: list[str] = []
    for item in value:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def parse_user_data(payload: object) -> UserData | None:
    if not isinstance(payload, dict):
        return None
    return UserData(
        is_favorite=bool(payload.get("isFavorite")),
        play_count=int(payload.get("playCount") or 0),
        last_played_at=parse_jellyfin_time(
            payload.get("lastPlayedDate") if isinstance(payload.get("lastPlayedDate"), str) else None
        ),
        playback_position_ms=ticks_to_ms(
            int(payload["playbackPositionTicks"]) if payload.get("playbackPositionTicks") is not None else None
        ),
        played=bool(payload.get("played")),
    )


def parse_item(payload: object) -> JellyfinItem | None:
    data = camelize(payload)
    if not isinstance(data, dict) or not data.get("id"):
        return None
    item_type = str(data.get("type") or "")
    return JellyfinItem(
        id=str(data["id"]),
        name=str(data.get("name") or ""),
        type=item_type,
        path=str(data["path"]) if data.get("path") else None,
        genres=[str(g) for g in data.get("genres") or [] if g],
        tags=[str(t) for t in data.get("tags") or [] if t],
        year=int(data["productionYear"]) if data.get("productionYear") is not None else None,
        duration_ms=ticks_to_ms(int(data["runTimeTicks"]) if data.get("runTimeTicks") is not None else None),
        track_number=int(data["indexNumber"]) if data.get("indexNumber") is not None else None,
        disc_number=int(data["parentIndexNumber"]) if data.get("parentIndexNumber") is not None else None,
        album_id=str(data["albumId"]) if data.get("albumId") else None,
        artist_ids=_named_ids(data.get("artistItems")),
        album_artist_ids=_named_ids(data.get("albumArtists")),
        provider_ids={str(k): str(v) for k, v in (data.get("providerIds") or {}).items() if v},
        date_modified=parse_jellyfin_time(
            data.get("dateLastSaved") if isinstance(data.get("dateLastSaved"), str) else None
        )
        or parse_jellyfin_time(data.get("dateModified") if isinstance(data.get("dateModified"), str) else None),
        user_data=parse_user_data(data.get("userData")),
        has_lyrics=bool(data.get("hasLyrics")),
        production_locations=[str(p) for p in data.get("productionLocations") or [] if p],
    )


def parse_item_page(payload: object, *, start_index: int) -> ItemPage:
    data = camelize(payload)
    if not isinstance(data, dict):
        return ItemPage(items=[], start_index=start_index, total=0)
    raw_items = data.get("items") or []
    items: list[JellyfinItem] = []
    if isinstance(raw_items, list):
        for row in raw_items:
            parsed = parse_item(row)
            if parsed is not None:
                items.append(parsed)
    total = data.get("totalRecordCount")
    return ItemPage(
        items=items,
        start_index=int(data.get("startIndex") or start_index),
        total=int(total) if total is not None else start_index + len(items),
    )
