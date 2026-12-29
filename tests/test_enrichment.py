from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.candidates.catalog import load_catalog
from jellyfy_sr.config import Settings
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.jellyfin.enrichment import enrich, pick_audiodb_tags, pick_tags
from jellyfy_sr.jellyfin.models import parse_item
from jellyfy_sr.jellyfin.sync import SyncService
from tests.conftest import require_database


def test_genres_come_before_tags_and_downvoted_entries_are_dropped() -> None:
    payload = {
        "genres": [{"name": "rock", "count": 1}],
        "tags": [{"name": "british", "count": 5}, {"name": "rock", "count": 3}, {"name": "spam", "count": 0}],
    }
    assert pick_tags(payload) == ["rock", "british"]


def test_audiodb_tags_skip_empty_fields_and_qualify_speed() -> None:
    record = {"strGenre": "Rock", "strStyle": "Rock/Pop", "strMood": " ", "strTheme": None, "strSpeed": "Slow"}
    assert pick_audiodb_tags(record) == ["Rock/Pop", "Slow tempo"]


@pytest.fixture
def session() -> Generator[Session, None, None]:
    db_session = sessionmaker(bind=create_engine(require_database()), expire_on_commit=False)()
    try:
        yield db_session
        db_session.rollback()
    finally:
        db_session.close()


@pytest.mark.integration
def test_synced_ids_are_enriched_once_and_survive_the_next_sync(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"mb-{suffix}", "Home")
    mbid = str(uuid4())
    item = parse_item(
        {
            "Id": f"ar-{suffix}",
            "Name": "Radiohead",
            "Type": "MusicArtist",
            "ProviderIds": {"MusicBrainzArtist": mbid},
        }
    )
    service = SyncService(session, client=None, settings=Settings())
    service._upsert_artist(server.id, item)
    artist = repo.get_artist_by_jellyfin_id(server.id, item.id)
    track = repo.upsert_track(server.id, f"t-{suffix}", "Creep", artist_id=artist.id)
    session.commit()
    asked: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.host == "www.theaudiodb.com":
            assert "test@example.com" not in request.headers["User-Agent"]
            found = request.url.params["i"] == mbid
            return httpx.Response(200, json={"artists": [{"strMood": "Sad"}] if found else None, "album": None})
        if request.url.path.endswith(mbid):
            return httpx.Response(200, json={"tags": [{"name": "Art-Rock", "count": 2}]})
        return httpx.Response(404)

    for _ in range(2):
        enrich(session, contact="test@example.com", transport=httpx.MockTransport(respond), sleep=lambda _s: None)
    service._upsert_artist(server.id, item)

    assert asked.count(f"/ws/2/artist/{mbid}") == 1
    catalog = load_catalog(session, server_id=server.id, user_id=uuid4(), session_id=None)
    assert catalog.artists[artist.id].tags == ("art rock", "sad")
    assert catalog.tracks[track.id].tags == ("art rock", "sad")


@pytest.mark.integration
def test_only_empty_results_are_retried_on_refresh_or_after_the_retry_period(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"mb-{suffix}", "Home")
    mbid = str(uuid4())
    service = SyncService(session, client=None, settings=Settings())
    service._upsert_artist(
        server.id,
        parse_item(
            {"Id": f"ar-{suffix}", "Name": "New", "Type": "MusicArtist", "ProviderIds": {"MusicBrainzArtist": mbid}}
        ),
    )
    artist = repo.get_artist_by_jellyfin_id(server.id, f"ar-{suffix}")
    session.commit()
    asked: list[str] = []
    statuses: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host != "musicbrainz.org":
            return httpx.Response(200, json={})
        if request.url.path.endswith(mbid):
            asked.append(mbid)
            status = statuses.pop(0) if statuses else 200
            return httpx.Response(status, json={"tags": [{"name": "jazz", "count": 1}] if len(asked) > 2 else []})
        return httpx.Response(404)

    def run(**options: object) -> int:
        enrich(session, contact="t@example.com", transport=httpx.MockTransport(respond), sleep=lambda _s: None, **options)
        return len(asked)

    assert run() == 1
    assert run() == 1

    record = artist.extra_metadata["musicbrainz"]
    old = (datetime.fromisoformat(record["fetchedAt"]) - timedelta(days=91)).isoformat()
    artist.extra_metadata = {**artist.extra_metadata, "musicbrainz": {**record, "fetchedAt": old}}
    session.commit()
    statuses = [503] * 4
    assert run() == 5
    assert artist.extra_metadata["musicbrainz"]["fetchedAt"] == old

    statuses = [503]
    assert run() == 7
    assert run(refresh=True) == 7
    assert artist.extra_metadata["musicbrainz"]["tags"] == ["jazz"]
