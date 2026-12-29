from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.behavior.recommendations import ImpressionDraft, mark_displayed, persist_recommendation
from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import RecommendationImpression, RecommendationOutcome
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector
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


def _matured_request(session: Session, *, played: bool = True, displayed: bool = False):
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"leak-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    track = repo.upsert_track(server.id, f"t-{suffix}", "Song", duration_ms=180000)
    served = FeatureVector()
    served.set("userTrack.playCount", 1.0)
    request = persist_recommendation(
        session,
        server_id=server.id,
        user_id=user.id,
        recommendation_type=RecommendationType.HOME,
        impressions=[ImpressionDraft(track_id=track.id, position=0, score=0.5)],
        context={"features": {str(track.id): served.to_record()}},
        requested_at=datetime(2026, 8, 1, 12, 0, tzinfo=timezone.utc),
    )
    if displayed:
        mark_displayed(session, request, [0])
    impression = session.scalar(
        select(RecommendationImpression).where(RecommendationImpression.recommendation_request_id == request.id)
    )
    outcome = session.scalar(
        select(RecommendationOutcome).where(RecommendationOutcome.impression_id == impression.id)
    )
    if played:
        outcome.played = True
        outcome.completion_ratio = 0.9
        outcome.completed = True
    outcome.outcome_status = OutcomeStatus.TRAINING_READY.value
    session.flush()
    return user, track, request


def _examples(session: Session, request, settings: Settings | None = None):
    return [item for item in build_dataset(session, settings or Settings()) if item.request_id == request.id]


def test_dataset_uses_the_features_logged_at_serving_time(session: Session) -> None:
    user, track, request = _matured_request(session)
    BehaviorRepository(session).upsert_user_track_state(
        user.id, track.id, play_count=12, is_favorite=True, total_play_ms=200000
    )

    [example] = _examples(session, request)

    assert example.features.get("userTrack.playCount") == 1.0
    assert not example.features.is_available("userTrack.favorite")


def test_never_seen_recommendations_are_not_graded(session: Session) -> None:
    _, _, ignored = _matured_request(session, played=False)
    _, _, shown = _matured_request(session, played=False, displayed=True)

    assert _examples(session, ignored) == []
    assert len(_examples(session, shown)) == 1


def test_excluded_test_accounts_are_not_trained_on(session: Session) -> None:
    user, _, request = _matured_request(session)
    settings = Settings(training=TrainingSettings(excluded_users=[user.jellyfin_user_id]))

    assert _examples(session, request, settings) == []
