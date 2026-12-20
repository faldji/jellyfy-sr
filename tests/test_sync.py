from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import ListeningEvent, Track, UserTrackState
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.feedback import ListeningEventType
from jellyfy_sr.jellyfin.media import hash_file
from jellyfy_sr.jellyfin.models import JellyfinItem
from jellyfy_sr.jellyfin.sync import SyncService
from tests.conftest import require_database
from tests.fakes import FakeJellyfinClient, sample_library

pytestmark = pytest.mark.integration


@pytest.fixture
def engine() -> Engine:
    return create_engine(require_database(), pool_pre_ping=True)


@pytest.fixture
def session(engine: Engine) -> Generator[Session, None, None]:
    db_session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield db_session
        db_session.rollback()
    finally:
        db_session.close()


def _settings(tmp_path: Path | None = None) -> Settings:
    settings = Settings()
    if tmp_path is not None:
        settings.media.paths = [str(tmp_path)]
    settings.sync.page_size = 2
    return settings


def test_full_sync_rebuilds_projection(session: Session) -> None:
    prefix = uuid4().hex[:8]
    sample = sample_library(prefix)
    client = FakeJellyfinClient(server_id=f"srv-{prefix}", **sample)
    report = SyncService(session, client, _settings()).run(full=True)

    repo = LibraryRepository(session)
    server = repo.get_server_by_jellyfin_id(f"srv-{prefix}")
    assert server is not None
    track = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track")
    assert track is not None
    assert track.title == "Paranoid Android"
    assert track.id != track.jellyfin_id
    artist = repo.get_artist_by_jellyfin_id(server.id, f"{prefix}-artist")
    assert artist is not None
    assert track.artist_id == artist.id
    user = repo.get_user_by_jellyfin_id(server.id, f"{prefix}-user")
    assert user is not None
    state = session.get(UserTrackState, (user.id, track.id))
    assert state is not None
    assert state.is_favorite is True
    assert state.play_count == 4
    events = session.scalars(select(ListeningEvent).where(ListeningEvent.track_id == track.id)).all()
    assert any(event.event_type is ListeningEventType.FAVORITE for event in events)
    assert all(event.event_type is not ListeningEventType.PLAY_PROGRESS for event in events)
    assert report.tracks_upserted == 1


def test_internal_id_stable_across_resync(session: Session) -> None:
    prefix = uuid4().hex[:8]
    sample = sample_library(prefix)
    client = FakeJellyfinClient(server_id=f"srv-{prefix}", **sample)
    service = SyncService(session, client, _settings())
    service.run(full=True)
    repo = LibraryRepository(session)
    server = repo.get_server_by_jellyfin_id(f"srv-{prefix}")
    assert server is not None
    first = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track")
    assert first is not None
    service.run(full=True)
    second = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track")
    assert second is not None
    assert first.id == second.id


def test_incremental_sync_resumes_after_interrupt(session: Session) -> None:
    prefix = uuid4().hex[:8]
    sample = sample_library(prefix)
    extra = JellyfinItem(id=f"{prefix}-track-b", name="Karma Police", type="Audio")
    extra2 = JellyfinItem(id=f"{prefix}-track-c", name="No Surprises", type="Audio")
    sample["tracks"].extend([extra, extra2])
    client = FakeJellyfinClient(server_id=f"srv-{prefix}", fail_on_page_call=4, **sample)
    service = SyncService(session, client, _settings())
    with pytest.raises(RuntimeError, match="interrupt"):
        service.run(full=True)

    repo = LibraryRepository(session)
    server = repo.get_server_by_jellyfin_id(f"srv-{prefix}")
    assert server is not None
    state = repo.get_sync_state(server.id)
    assert state is not None
    assert state.library_sync_cursor is not None
    assert "tracks" in state.library_sync_cursor

    client.fail_on_page_call = None
    report = service.run()
    assert report.resumed is True
    assert repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track-c") is not None
    track_starts = [start for kind, start, _ in client.page_calls if kind == "Audio"]
    assert 0 in track_starts
    assert any(start > 0 for start in track_starts)


def test_deletion_tombstones_without_erasing_history(session: Session) -> None:
    prefix = uuid4().hex[:8]
    sample = sample_library(prefix)
    client = FakeJellyfinClient(server_id=f"srv-{prefix}", **sample)
    service = SyncService(session, client, _settings())
    service.run(full=True)
    repo = LibraryRepository(session)
    server = repo.get_server_by_jellyfin_id(f"srv-{prefix}")
    assert server is not None
    track = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track")
    user = repo.get_user_by_jellyfin_id(server.id, f"{prefix}-user")
    assert track is not None and user is not None
    event_count = len(session.scalars(select(ListeningEvent).where(ListeningEvent.track_id == track.id)).all())
    assert event_count >= 1

    client.catalog["Audio"] = []
    service.run(full=True)
    session.refresh(track)
    assert track.available is False
    assert track.retired_at is not None
    remaining = session.scalars(select(ListeningEvent).where(ListeningEvent.track_id == track.id)).all()
    assert len(remaining) == event_count
    with pytest.raises(IntegrityError):
        session.execute(text("DELETE FROM library.tracks WHERE id = :id"), {"id": track.id})
        session.flush()


def test_media_hash_remaps_changed_jellyfin_id(session: Session, tmp_path: Path) -> None:
    prefix = uuid4().hex[:8]
    music = tmp_path / "library"
    music.mkdir()
    audio = music / "song.flac"
    audio.write_bytes(b"unique-audio-bytes")
    sample = sample_library(prefix)
    sample["tracks"][0].path = str(audio)
    client = FakeJellyfinClient(server_id=f"srv-{prefix}", **sample)
    service = SyncService(session, client, _settings(music))
    service.run(full=True)

    repo = LibraryRepository(session)
    server = repo.get_server_by_jellyfin_id(f"srv-{prefix}")
    assert server is not None
    original = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track")
    assert original is not None
    original_id = original.id
    # A first sync does not hash the library. Embeddings stores the hash later.
    assert original.media_hash is None
    assert (original.extra_metadata or {}).get("sourcePath") == str(audio)
    original.media_hash = hash_file(audio)
    session.commit()

    sample["tracks"][0].id = f"{prefix}-track-rebuilt"
    client.catalog["Audio"] = sample["tracks"]
    report = service.run(full=True)

    remapped = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track-rebuilt")
    assert remapped is not None
    assert remapped.id == original_id
    assert remapped.jellyfin_id == f"{prefix}-track-rebuilt"
    assert report.remapped == 1
    assert repo.get_track_by_jellyfin_id(server.id, f"{prefix}-track") is None

    other = music / "other.flac"
    other.write_bytes(b"different-audio-bytes")
    sample["tracks"].append(JellyfinItem(id=f"{prefix}-other", name="Other", type="Audio", path=str(other)))
    client.catalog["Audio"] = sample["tracks"]
    service.run(full=True)
    extra = repo.get_track_by_jellyfin_id(server.id, f"{prefix}-other")
    assert extra is not None
    assert extra.id != original_id
