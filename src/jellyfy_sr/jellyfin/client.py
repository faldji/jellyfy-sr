"""Server-side Jellyfin HTTP client (API token, not a user session)."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol
from urllib.parse import urljoin

import httpx

from jellyfy_sr import __version__
from jellyfy_sr.jellyfin.models import (
    ItemPage,
    JellyfinUser,
    SystemInfo,
    parse_item_page,
    parse_system_info,
    parse_users,
)

ITEM_FIELDS = ",".join(
    [
        "Path",
        "Genres",
        "Tags",
        "ProviderIds",
        "ProductionYear",
        "IndexNumber",
        "ParentIndexNumber",
        "RunTimeTicks",
        "AlbumId",
        "AlbumArtists",
        "ArtistItems",
        "DateCreated",
        "DateLastSaved",
        "ProductionLocations",
    ]
)


class JellyfinClient(Protocol):
    def system_info(self) -> SystemInfo: ...

    def list_users(self) -> list[JellyfinUser]: ...

    def page_items(
        self,
        item_type: str,
        *,
        start_index: int,
        limit: int,
        min_date: datetime | None = None,
    ) -> ItemPage: ...

    def page_item_ids(self, item_type: str, *, start_index: int, limit: int) -> ItemPage: ...

    def lyrics(self, item_id: str) -> list[str]: ...

    def page_user_items(
        self,
        user_id: str,
        item_type: str,
        *,
        start_index: int,
        limit: int,
        favorites_only: bool = False,
        played_only: bool = False,
    ) -> ItemPage: ...


class HttpJellyfinClient:
    def __init__(
        self,
        base_url: str,
        api_token: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("jellyfin.base_url is required")
        if not api_token:
            raise ValueError("jellyfin.api_token is required")
        self._base = base_url.rstrip("/") + "/"
        self._client = httpx.Client(
            base_url=self._base,
            timeout=timeout,
            transport=transport,
            headers={
                "Accept": "application/json",
                "X-Emby-Token": api_token,
                "Authorization": (
                    f'MediaBrowser Client="Jellyfy SR", Device="jellyfy-sr", '
                    f'DeviceId="jellyfy-sr", Version="{__version__}", Token="{api_token}"'
                ),
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpJellyfinClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, object] | None = None) -> object:
        response = self._client.get(urljoin(self._base, path.lstrip("/")), params=_clean_params(params))
        response.raise_for_status()
        if not response.content:
            return {}
        return response.json()

    def lyrics(self, item_id: str) -> list[str]:
        try:
            payload = self._get(f"/Audio/{item_id}/Lyrics")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return []
            raise
        rows = payload.get("Lyrics") if isinstance(payload, dict) else None
        return [str(row.get("Text") or "") for row in rows or []]

    def system_info(self) -> SystemInfo:
        return parse_system_info(self._get("/System/Info"))

    def list_users(self) -> list[JellyfinUser]:
        return parse_users(self._get("/Users"))

    def page_items(
        self,
        item_type: str,
        *,
        start_index: int,
        limit: int,
        min_date: datetime | None = None,
    ) -> ItemPage:
        params: dict[str, object] = {
            "Recursive": "true",
            "StartIndex": start_index,
            "Limit": limit,
            "EnableImages": "false",
            "EnableUserData": "false",
            "Fields": ITEM_FIELDS,
            "SortBy": "SortName",
            "SortOrder": "Ascending",
        }
        if min_date is not None:
            params["MinDateLastSaved"] = min_date.isoformat()
        path, extra = _collection_request(item_type)
        params.update(extra)
        return parse_item_page(self._get(path, params), start_index=start_index)

    def page_item_ids(self, item_type: str, *, start_index: int, limit: int) -> ItemPage:
        params: dict[str, object] = {
            "Recursive": "true",
            "StartIndex": start_index,
            "Limit": limit,
            "EnableImages": "false",
            "EnableUserData": "false",
            "EnableTotalRecordCount": "true",
            "Fields": "DateLastSaved",
            "SortBy": "SortName",
            "SortOrder": "Ascending",
        }
        path, extra = _collection_request(item_type)
        params.update(extra)
        return parse_item_page(self._get(path, params), start_index=start_index)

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
        filters: list[str] = []
        if favorites_only:
            filters.append("IsFavorite")
        if played_only:
            filters.append("IsPlayed")
        params: dict[str, object] = {
            "Recursive": "true",
            "IncludeItemTypes": item_type,
            "StartIndex": start_index,
            "Limit": limit,
            "EnableImages": "false",
            "EnableUserData": "true",
            "Fields": "UserData,Genres,RunTimeTicks,AlbumId,ArtistItems",
            "SortBy": "SortName",
        }
        if filters:
            params["Filters"] = ",".join(filters)
        return parse_item_page(
            self._get(f"/Users/{user_id}/Items", params),
            start_index=start_index,
        )


def _collection_request(item_type: str) -> tuple[str, dict[str, object]]:
    if item_type == "MusicArtist":
        return "/Artists", {}
    return "/Items", {"IncludeItemTypes": item_type}


def _clean_params(params: dict[str, object] | None) -> dict[str, object]:
    if not params:
        return {}
    return {key: value for key, value in params.items() if value is not None}
