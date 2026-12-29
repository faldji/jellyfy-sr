from __future__ import annotations

from jellyfy_sr.jellyfin.models import (
    camelize,
    parse_item,
    parse_item_page,
    parse_system_info,
    parse_users,
    ticks_to_ms,
)


def test_camelize_pascal_payload() -> None:
    assert camelize({"Id": "abc", "ArtistItems": [{"Id": "a", "Name": "X"}]}) == {
        "id": "abc",
        "artistItems": [{"id": "a", "name": "X"}],
    }


def test_ticks_to_ms() -> None:
    assert ticks_to_ms(10_000_000) == 1000
    assert ticks_to_ms(None) is None


def test_parse_system_info_and_users() -> None:
    info = parse_system_info({"Id": "srv", "ServerName": "Home"})
    assert info.id == "srv"
    assert info.name == "Home"
    users = parse_users([{"Id": "u1", "Name": "alice"}])
    assert users[0].id == "u1"


def test_parse_audio_item() -> None:
    item = parse_item(
        {
            "Id": "t1",
            "Name": "Song",
            "Type": "Audio",
            "Path": "/media/music/song.flac",
            "RunTimeTicks": 120_000_0000,
            "IndexNumber": 3,
            "ParentIndexNumber": 1,
            "ProductionYear": 1999,
            "AlbumId": "al1",
            "ArtistItems": [{"Id": "ar1", "Name": "A"}],
            "AlbumArtists": [{"Id": "ar1", "Name": "A"}],
            "Genres": ["rock"],
            "UserData": {"IsFavorite": True, "PlayCount": 2, "PlaybackPositionTicks": 50_000_000},
        }
    )
    assert item is not None
    assert item.duration_ms == 120_000
    assert item.track_number == 3
    assert item.artist_ids == ["ar1"]
    assert item.user_data is not None
    assert item.user_data.is_favorite is True
    assert item.user_data.playback_position_ms == 5000


def test_parse_item_page_total() -> None:
    page = parse_item_page(
        {"Items": [{"Id": "1", "Name": "A", "Type": "Audio"}], "TotalRecordCount": 9, "StartIndex": 0},
        start_index=0,
    )
    assert page.total == 9
    assert page.next_index == 1
    assert page.done is False
