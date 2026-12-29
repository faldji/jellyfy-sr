from __future__ import annotations

from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.candidates.catalog import load_catalog
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.embeddings.pipeline import build_embeddings
from tests.conftest import require_database

pytestmark = pytest.mark.integration


@pytest.fixture
def session() -> Generator[Session, None, None]:
    db_session = sessionmaker(bind=create_engine(require_database()), expire_on_commit=False)()
    try:
        yield db_session
        db_session.rollback()
    finally:
        db_session.close()


def test_pipeline_writes_metadata_and_taste_and_rebuilds_only_stale_rows(session: Session) -> None:
    settings = Settings()
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"emb-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"ua-{suffix}", "Listener")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    t1 = repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    t2 = repo.upsert_track(server.id, f"t2-{suffix}", "So What", genres=["jazz"])
    BehaviorRepository(session).upsert_user_track_state(
        user.id, t1.id, is_favorite=True, play_count=6, total_play_ms=180000
    )

    def catalog():
        return load_catalog(
            session, server_id=server.id, user_id=user.id, session_id=None,
            embedding_settings=settings.embeddings,
        )

    build_embeddings(session, settings, audio=False)
    built = catalog()
    assert {t1.id, t2.id} <= set(built.metadata_embeddings)
    assert built.user_taste is not None

    assert build_embeddings(session, settings, audio=False).metadata_upserted == 0

    artist.genres = ["art rock"]
    session.flush()
    stale = catalog()
    assert t1.id not in stale.metadata_embeddings
    assert t2.id in stale.metadata_embeddings

    rebuilt = build_embeddings(session, settings, audio=False)
    assert rebuilt.metadata_upserted == 1
    assert t1.id in catalog().metadata_embeddings
