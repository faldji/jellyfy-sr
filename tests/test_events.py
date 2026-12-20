from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.behavior.outcomes import recompute_outcomes
from jellyfy_sr.behavior.recommendations import ImpressionDraft, persist_recommendation
from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import ListeningEvent, RecommendationImpression, RecommendationOutcome
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.main import create_app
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


def _seed(session: Session) -> tuple:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"srv-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"user-{suffix}")
    track = repo.upsert_track(server.id, f"track-{suffix}", "Song", duration_ms=180000)
    session.commit()
    return server, user, track


def _client_for(user) -> TestClient:
    app = create_app()

    def override() -> AuthenticatedUser:
        return AuthenticatedUser(user=user, jellyfin_user_id=user.jellyfin_user_id)

    app.dependency_overrides[get_current_user] = override
    return TestClient(app)


def _payload(user, track, **overrides):
    body = {
        "eventId": f"evt-{uuid4().hex}",
        "eventType": "PLAY_START",
        "occurredAt": "2026-08-14T12:00:00Z",
        "userId": user.jellyfin_user_id,
        "sessionId": "mobile-session",
        "trackId": track.jellyfin_id,
        "source": "jellyfy-mobile",
        "positionMs": 0,
        "durationMs": 180000,
    }
    body.update(overrides)
    return body


def test_event_ingest_is_idempotent(session: Session) -> None:
    _server, user, track = _seed(session)
    client = _client_for(user)
    event_id = f"same-{uuid4().hex}"
    body = _payload(user, track, eventId=event_id)
    first = client.post("/api/v1/events", json=body)
    second = client.post("/api/v1/events", json=body)
    assert first.status_code == 200
    assert first.json() == {"accepted": True, "duplicate": False, "eventId": event_id}
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    count = session.scalar(
        select(func.count()).select_from(ListeningEvent).where(ListeningEvent.source_event_id == event_id)
    )
    assert count == 1


def test_recommendation_links_to_behavior_and_outcomes_recompute(session: Session) -> None:
    server, user, track = _seed(session)
    requested = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
    request = persist_recommendation(
        session,
        server_id=server.id,
        user_id=user.id,
        recommendation_type=RecommendationType.HOME,
        impressions=[ImpressionDraft(track_id=track.id, position=0, score=0.8)],
        requested_at=requested,
    )
    session.commit()
    client = _client_for(user)
    body = _payload(
        user,
        track,
        eventType="PLAY_COMPLETE",
        positionMs=180000,
        recommendation={"requestId": str(request.id), "position": 0},
    )
    assert client.post("/api/v1/events", json=body).status_code == 200
    session.expire_all()
    event = session.scalar(select(ListeningEvent).where(ListeningEvent.source_event_id == body["eventId"]))
    assert event is not None
    assert event.recommendation_request_id == request.id
    updated = recompute_outcomes(
        session, Settings(), now=requested + timedelta(hours=25)
    )
    session.commit()
    assert updated >= 1
    impression = session.scalar(
        select(RecommendationImpression).where(
            RecommendationImpression.recommendation_request_id == request.id
        )
    )
    assert impression is not None
    outcome = session.scalar(
        select(RecommendationOutcome).where(RecommendationOutcome.impression_id == impression.id)
    )
    assert outcome is not None
    assert outcome.played is True
    assert outcome.completed is True
    assert outcome.outcome_status in {
        OutcomeStatus.MATURE.value,
        OutcomeStatus.TRAINING_READY.value,
    }


def test_skip_without_timing_is_rejected(session: Session) -> None:
    _server, user, track = _seed(session)
    client = _client_for(user)
    body = _payload(user, track, eventType="SKIP")
    body.pop("positionMs")
    response = client.post("/api/v1/events", json=body)
    assert response.status_code == 400


def test_user_id_mismatch_is_forbidden(session: Session) -> None:
    _server, user, track = _seed(session)
    client = _client_for(user)
    body = _payload(user, track, userId="someone-else")
    assert client.post("/api/v1/events", json=body).status_code == 403


def test_missing_auth_is_unauthorized() -> None:
    response = TestClient(create_app()).post(
        "/api/v1/events",
        json={
            "eventId": "x",
            "eventType": "PLAY_START",
            "occurredAt": "2026-08-14T12:00:00Z",
            "userId": "u",
            "trackId": "t",
        },
    )
    assert response.status_code == 401
