from __future__ import annotations

import httpx
import pytest

from jellyfy_sr.jellyfin.client import HttpJellyfinClient


def test_client_requires_token() -> None:
    with pytest.raises(ValueError):
        HttpJellyfinClient("http://jellyfin:8096", "")


def test_http_client_pages_items() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Emby-Token"] == "secret"
        if request.url.path.endswith("/System/Info"):
            return httpx.Response(200, json={"Id": "srv", "ServerName": "Home"})
        if request.url.path.endswith("/Artists"):
            return httpx.Response(
                200,
                json={"Items": [{"Id": "a1", "Name": "Artist", "Type": "MusicArtist"}], "TotalRecordCount": 1},
            )
        raise AssertionError(request.url)

    client = HttpJellyfinClient(
        "http://jellyfin:8096",
        "secret",
        transport=httpx.MockTransport(handler),
    )
    info = client.system_info()
    assert info.id == "srv"
    page = client.page_items("MusicArtist", start_index=0, limit=50)
    assert page.items[0].id == "a1"
    client.close()
