from __future__ import annotations

from jellyfy_sr.api.auth import parse_access_token


def test_parse_mediabrowser_token() -> None:
    header = (
        'MediaBrowser Client="Jellyfy", Device="phone", DeviceId="dev", '
        'Version="1.0.0", Token="abc-token"'
    )
    assert parse_access_token(header) == "abc-token"


def test_parse_x_emby_token_header() -> None:
    assert parse_access_token(None, "plain-token") == "plain-token"


def test_parse_missing_token() -> None:
    assert parse_access_token("MediaBrowser Client=\"Jellyfy\"") is None
    assert parse_access_token(None, None) is None
