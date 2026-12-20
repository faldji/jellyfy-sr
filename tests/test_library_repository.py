from __future__ import annotations

from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.db.models import ListeningEvent
from jellyfy_sr.db.repositories import LibraryRepository, utcnow
from jellyfy_sr.domain.feedback import ListeningEventType
from tests.conftest import require_database

pytestmark = pytest.mark.integration


@pytest.fixture
def engine() -> Engine:
    return create_engine(require_database(), pool_pre_ping=True)


@pytest.fixture
def session(engine: Engine) -> Generator[Session, None, None]:
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db_session = factory()
    try:
        yield db_session
        db_session.rollback()
    finally:
        db_session.close()


def test_can_store_server_user_and_library_entities(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]

    server = repo.upsert_server(f"jellyfin-server-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"jellyfin-user-{suffix}")
    artist = repo.upsert_artist(server.id, f"artist-{suffix}", "Radiohead", genres=["rock"])
    album = repo.upsert_album(
        server.id, f"album-{suffix}", "OK Computer", artist_id=artist.id, year=1997
    )
    track = repo.upsert_track(
        server.id,
        f"track-{suffix}",
        "Paranoid Android",
        artist_id=artist.id,
        album_id=album.id,
        duration_ms=383000,
        media_hash=f"hash-{suffix}",
    )
    session.flush()

    again = repo.upsert_track(server.id, f"track-{suffix}", "Paranoid Android (remaster)")
    session.flush()

    assert user.jellyfin_user_id == f"jellyfin-user-{suffix}"
    assert track.id == again.id
    assert again.title == "Paranoid Android (remaster)"
    assert again.available is True
    assert repo.get_track_by_media_hash(server.id, f"hash-{suffix}") is not None


def test_tombstone_keeps_history_and_blocks_hard_delete(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"jellyfin-server-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"jellyfin-user-{suffix}")
    track = repo.upsert_track(server.id, f"track-{suffix}", "Karma Police")
    session.flush()

    session.add(
        ListeningEvent(
            server_id=server.id,
            user_id=user.id,
            track_id=track.id,
            event_type=ListeningEventType.PLAY_START,
            occurred_at=utcnow(),
            source="test",
            source_event_id=f"evt-{suffix}",
        )
    )
    session.flush()

    repo.tombstone_track(track)
    session.flush()
    session.refresh(track)
    assert track.available is False
    assert track.retired_at is not None

    with pytest.raises(IntegrityError):
        session.execute(text("DELETE FROM library.tracks WHERE id = :id"), {"id": track.id})
        session.flush()
