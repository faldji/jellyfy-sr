from __future__ import annotations

from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.candidates.catalog import load_catalog
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import TrackEmbedding, UserEmbedding
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.embeddings.pipeline import build_embeddings
from tests.conftest import require_database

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


def test_pipeline_writes_metadata_cf_and_taste(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"emb-{suffix}", "Home")
    user_a = repo.upsert_user(server.id, f"ua-{suffix}")
    user_b = repo.upsert_user(server.id, f"ub-{suffix}")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    t1 = repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    t2 = repo.upsert_track(server.id, f"t2-{suffix}", "Creep", artist_id=artist.id, genres=["rock"])
    t3 = repo.upsert_track(server.id, f"t3-{suffix}", "So What", genres=["jazz"])
    behavior = BehaviorRepository(session)
    behavior.upsert_user_track_state(user_a.id, t1.id, is_favorite=True, play_count=6, total_play_ms=180000)
    behavior.upsert_user_track_state(user_a.id, t2.id, play_count=3, total_play_ms=90000)
    behavior.upsert_user_track_state(user_b.id, t1.id, play_count=4, total_play_ms=120000)
    behavior.upsert_user_track_state(user_b.id, t3.id, play_count=5, total_play_ms=150000)
    session.flush()

    report = build_embeddings(session, Settings(), full=True, audio=False)
    assert report.metadata_upserted >= 3
    assert report.users_taste >= 1
    assert report.collaborative_tracks >= 1

    stored = session.scalars(select(TrackEmbedding).where(TrackEmbedding.embedding_type == "metadata")).all()
    assert {row.track_id for row in stored} >= {t1.id, t2.id, t3.id}
    tastes = session.scalars(
        select(UserEmbedding).where(
            UserEmbedding.user_id == user_a.id, UserEmbedding.embedding_type == "long_term_taste"
        )
    ).all()
    assert tastes
    catalog = load_catalog(session, server_id=server.id, user_id=user_a.id, session_id=None)
    assert catalog.user_taste is not None
    assert t1.id in catalog.track_taste_embeddings
    assert catalog.metadata_embeddings[t1.id] == catalog.track_taste_embeddings[t1.id]
