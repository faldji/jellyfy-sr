from __future__ import annotations

from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.candidates.engine import CandidateEngine
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.candidate import PERSONAL, RecommendationContext
from jellyfy_sr.domain.recommendation import RecommendationType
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


def test_engine_runs_from_database_snapshot(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"cand-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    liked = repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    other = repo.upsert_track(server.id, f"t2-{suffix}", "Creep", artist_id=artist.id, genres=["rock"])
    from jellyfy_sr.db.behavior import BehaviorRepository

    BehaviorRepository(session).upsert_user_track_state(user.id, liked.id, is_favorite=True, play_count=4)
    session.commit()

    context = RecommendationContext(
        user_id=user.id,
        server_id=server.id,
        surface=RecommendationType.HOME,
        current_track_id=liked.id,
    )
    results = CandidateEngine().generate_from_session(session, context)
    assert results
    assert all(item.sources for item in results)
    assert any(PERSONAL in item.sources or item.track_id == other.id for item in results)
