from __future__ import annotations

import httpx

from jellyfy_sr.api.auth import clear_auth_cache, jellyfin_auth_headers, parse_access_token, resolve_jellyfin_user_id


def test_parse_mediabrowser_token() -> None:
    header = (
        'MediaBrowser Client="Jellyfy", Device="phone", DeviceId="dev", '
        'Version="1.0.0", Token="abc-token"'
    )
    assert parse_access_token(header) == "abc-token"


def test_parse_x_emby_token_header() -> None:
    assert parse_access_token(None, "plain-token") == "plain-token"


def test_parse_missing_token() -> None:
    assert parse_access_token('MediaBrowser Client="Jellyfy"') is None
    assert parse_access_token(None, None) is None


def test_users_me_sends_mediabrowser_authorization(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> httpx.Response:
        captured["url"] = url
        captured["headers"] = headers
        captured["timeout"] = timeout
        return httpx.Response(200, json={"Id": "user-1"})

    monkeypatch.setattr(httpx, "get", fake_get)
    clear_auth_cache()
    player = 'MediaBrowser Client="Jellyfy", Device="web", DeviceId="d1", Version="1", Token="user-token"'
    assert resolve_jellyfin_user_id("user-token", base_url="http://jellyfin:8096/", authorization=player) == "user-1"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == player
    assert headers["X-Emby-Token"] == "user-token"
    assert captured["url"] == "http://jellyfin:8096/Users/Me"


def test_users_me_builds_mediabrowser_header_without_player_authorization() -> None:
    headers = jellyfin_auth_headers("api-key")
    assert headers["Authorization"].startswith("MediaBrowser ")
    assert 'Token="api-key"' in headers["Authorization"]
    assert headers["X-Emby-Token"] == "api-key"
