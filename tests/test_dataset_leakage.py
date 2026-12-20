from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.behavior.recommendations import ImpressionDraft, persist_recommendation
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import RecommendationImpression, RecommendationOutcome
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.feedback import ListeningEventType, OutcomeStatus
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.training.dataset import build_dataset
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


def test_dataset_features_ignore_behavior_after_request(session: Session) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"leak-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    track = repo.upsert_track(server.id, f"t-{suffix}", "Song", duration_ms=180000)
    requested_at = datetime(2026, 8, 1, 12, 0, tzinfo=timezone.utc)
    later = requested_at + timedelta(days=2)
    request = persist_recommendation(
        session,
        server_id=server.id,
        user_id=user.id,
        recommendation_type=RecommendationType.HOME,
        impressions=[ImpressionDraft(track_id=track.id, position=0, score=0.5)],
        requested_at=requested_at,
    )
    impression = session.scalar(
        select(RecommendationImpression).where(RecommendationImpression.recommendation_request_id == request.id)
    )
    assert impression is not None
    outcome = session.scalar(
        select(RecommendationOutcome).where(RecommendationOutcome.impression_id == impression.id)
    )
    assert outcome is not None
    outcome.played = True
    outcome.completion_ratio = 0.9
    outcome.completed = True
    outcome.outcome_status = OutcomeStatus.TRAINING_READY.value
    behavior = BehaviorRepository(session)
    behavior.upsert_user_track_state(
        user.id,
        track.id,
        play_count=12,
        last_played_at=later,
        total_play_ms=200000,
        is_favorite=True,
    )
    behavior.insert_listening_event(
        server_id=server.id,
        user_id=user.id,
        track_id=track.id,
        event_type=ListeningEventType.PLAY_COMPLETE,
        occurred_at=later,
        source="test",
        source_event_id=f"evt-{suffix}",
    )
    session.flush()
    examples = build_dataset(session, Settings())
    matched = [item for item in examples if item.request_id == request.id]
    assert matched
    features = matched[0].features
    assert features.get("userTrack.playCount") == 0.0
    assert features.get("userTrack.favorite") == 0.0
    assert requested_at == matched[0].requested_at
