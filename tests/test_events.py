from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier, local
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.behavior.ingest import _apply_projection
from jellyfy_sr.behavior.outcomes import recompute_outcomes
from jellyfy_sr.behavior.recommendations import ImpressionDraft, persist_recommendation
from jellyfy_sr.behavior.sessions import resolve_session
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import (
    ListeningEvent, ListeningSession, RecommendationImpression, RecommendationOutcome,
    RecommendationRequest, Track, User, UserTrackState,
)
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.domain.feedback import ListeningEventType, OutcomeStatus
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


def test_duplicate_event_does_not_change_session_or_impression(session: Session) -> None:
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
    impression = session.scalar(
        select(RecommendationImpression).where(
            RecommendationImpression.recommendation_request_id == request.id
        )
    )
    initial_exposure = impression.exposure_level
    client = _client_for(user)
    body = _payload(user, track, sessionId="original")
    assert client.post("/api/v1/events", json=body).json()["duplicate"] is False
    original = session.scalar(
        select(ListeningSession).where(
            ListeningSession.user_id == user.id,
            ListeningSession.client_session_id == "original",
        )
    )
    assert original.last_activity_at == requested

    retry = {
        **body,
        "eventType": "SKIP",
        "occurredAt": "2026-08-14T13:00:00Z",
        "recommendation": {"requestId": str(request.id), "position": 0},
    }
    assert client.post("/api/v1/events", json=retry).json()["duplicate"] is True
    assert client.post("/api/v1/events", json={**retry, "sessionId": "other"}).json()["duplicate"] is True
    session.expire_all()
    assert original.last_activity_at == requested
    assert impression.exposure_level == initial_exposure
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user.id)
    ) == 1


def test_concurrent_duplicate_events_only_create_one_session(session: Session, monkeypatch) -> None:
    _server, user, track = _seed(session)
    body = _payload(user, track)
    barrier = Barrier(2)
    insert = BehaviorRepository.insert_listening_event

    def synchronized_insert(self, **kwargs):
        barrier.wait(timeout=10)
        return insert(self, **kwargs)

    monkeypatch.setattr(BehaviorRepository, "insert_listening_event", synchronized_insert)

    def send(client_session_id):
        return _client_for(user).post(
            "/api/v1/events", json={**body, "sessionId": client_session_id}
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(send, ("one", "two")))
    assert all(response.status_code == 200 for response in responses)
    assert sorted(response.json()["duplicate"] for response in responses) == [False, True]
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user.id)
    ) == 1
    event = session.scalar(
        select(ListeningEvent).where(ListeningEvent.source_event_id == body["eventId"])
    )
    assert event.session_id is not None


def test_failed_projection_rolls_back_event_and_session(session: Session, monkeypatch) -> None:
    _server, user, track = _seed(session)
    app = create_app()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user=user, jellyfin_user_id=user.jellyfin_user_id
    )

    def fail_projection(*_args):
        raise RuntimeError("projection failed")

    monkeypatch.setattr("jellyfy_sr.behavior.ingest._apply_projection", fail_projection)
    body = _payload(user, track)
    response = TestClient(app, raise_server_exceptions=False).post("/api/v1/events", json=body)
    assert response.status_code == 500
    assert session.scalar(
        select(func.count()).select_from(ListeningEvent).where(ListeningEvent.source_event_id == body["eventId"])
    ) == 0
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user.id)
    ) == 0


@pytest.mark.parametrize("event_type", [ListeningEventType.PLAY_START, ListeningEventType.PLAY_COMPLETE])
@pytest.mark.parametrize("existing", [False, True])
def test_concurrent_playback_projections_preserve_counts_and_latest_time(
    session: Session, engine: Engine, monkeypatch, event_type, existing,
) -> None:
    _server, user, track = _seed(session)
    user_id, track_id = user.id, track.id
    at = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
    if existing:
        BehaviorRepository(session).upsert_user_track_state(
            user_id, track_id, is_favorite=True, play_count=5,
            total_play_ms=5000, last_played_at=at + timedelta(minutes=2),
        )
        session.commit()

    start = Barrier(2)
    read = Barrier(2)
    original_get = BehaviorRepository.get_user_track_state

    def synchronized_get(self, *args):
        state = original_get(self, *args)
        read.wait(timeout=10)
        return state

    monkeypatch.setattr(BehaviorRepository, "get_user_track_state", synchronized_get)

    def project(offset):
        with Session(engine) as worker:
            worker_user = worker.get(User, user_id)
            worker_track = worker.get(Track, track_id)
            start.wait(timeout=10)
            _apply_projection(
                BehaviorRepository(worker), worker_user, worker_track, event_type,
                at + timedelta(minutes=offset), 1000,
            )
            worker.commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(project, (0, 1)))

    session.expire_all()
    state = session.get(UserTrackState, (user_id, track_id))
    assert state.play_count == (5 if existing else 0) + (
        2 if event_type is ListeningEventType.PLAY_START else 0
    )
    assert state.total_play_ms == (5000 if existing else 0) + 2000
    assert state.last_played_at == at + timedelta(minutes=2 if existing else 1)
    assert state.is_favorite is existing


def test_playback_sets_missing_last_played_time(session: Session) -> None:
    _server, user, track = _seed(session)
    behavior = BehaviorRepository(session)
    behavior.upsert_user_track_state(user.id, track.id, is_favorite=True)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    _apply_projection(behavior, user, track, ListeningEventType.SKIP, at, 12000)
    state = session.get(UserTrackState, (user.id, track.id))
    assert state.last_played_at == at
    assert state.is_favorite is True
    assert state.total_play_ms == 12000


@pytest.mark.parametrize("client_session_id", [None, "mobile"])
def test_concurrent_session_creation_reuses_one_session(
    session: Session, engine: Engine, monkeypatch, client_session_id,
) -> None:
    _server, user, _track = _seed(session)
    user_id = user.id
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    barrier = Barrier(2)
    seen = local()
    method = "get_session_by_client_id" if client_session_id else "latest_session"
    original = getattr(BehaviorRepository, method)

    def synchronized_lookup(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not getattr(seen, "waited", False):
            seen.waited = True
            barrier.wait(timeout=10)
        return result

    monkeypatch.setattr(BehaviorRepository, method, synchronized_lookup)

    def create(_index):
        with Session(engine) as worker:
            row = resolve_session(
                BehaviorRepository(worker), worker.get(User, user_id),
                client_session_id=client_session_id, occurred_at=at,
                event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
            )
            result = row.id
            worker.commit()
            return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(create, (0, 1)))
    assert ids[0] == ids[1]
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user_id)
    ) == 1


@pytest.mark.parametrize("client_session_id", [None, "mobile"])
def test_session_activity_refreshes_stale_identity_map(
    session: Session, engine: Engine, client_session_id,
) -> None:
    server, user, _track = _seed(session)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    row = BehaviorRepository(session).create_session(
        server_id=server.id, user_id=user.id, client_session_id=client_session_id, at=at,
    )
    session.commit()
    with Session(engine) as older, Session(engine) as newer:
        stale = older.get(ListeningSession, row.id)
        assert stale.last_activity_at == at
        resolve_session(
            BehaviorRepository(newer), newer.get(User, user.id),
            client_session_id=client_session_id, occurred_at=at + timedelta(minutes=10),
            event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
        )
        newer.commit()
        resolve_session(
            BehaviorRepository(older), older.get(User, user.id),
            client_session_id=client_session_id, occurred_at=at + timedelta(minutes=5),
            event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
        )
        older.commit()
    session.refresh(row)
    assert row.last_activity_at == at + timedelta(minutes=10)


def test_concurrent_expired_sessions_create_one_successor(session: Session, engine: Engine) -> None:
    server, user, _track = _seed(session)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    BehaviorRepository(session).create_session(
        server_id=server.id, user_id=user.id, client_session_id=None, at=at,
    )
    session.commit()
    barrier = Barrier(2)

    def create(_index):
        with Session(engine) as worker:
            worker_user = worker.get(User, user.id)
            barrier.wait(timeout=10)
            row = resolve_session(
                BehaviorRepository(worker), worker_user, client_session_id=None,
                occurred_at=at + timedelta(minutes=31),
                event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
            )
            result = row.id
            worker.commit()
            return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(create, (0, 1)))
    assert ids[0] == ids[1]
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user.id)
    ) == 2


def test_existing_client_sessions_do_not_block_each_other(session: Session, engine: Engine) -> None:
    server, user, _track = _seed(session)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    behavior = BehaviorRepository(session)
    for client_id in ("first", "second"):
        behavior.create_session(
            server_id=server.id, user_id=user.id, client_session_id=client_id, at=at,
        )
    session.commit()
    barrier = Barrier(2)

    def touch(client_id):
        with Session(engine) as worker:
            row = resolve_session(
                BehaviorRepository(worker), worker.get(User, user.id),
                client_session_id=client_id, occurred_at=at + timedelta(minutes=1),
                event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
            )
            barrier.wait(timeout=10)
            worker.commit()
            return row.id

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(touch, ("first", "second")))
    assert ids[0] != ids[1]


def test_late_playback_matches_historical_window_without_changing_future_session(
    session: Session,
) -> None:
    server, user, _track = _seed(session)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    behavior = BehaviorRepository(session)
    historical = behavior.create_session(
        server_id=server.id, user_id=user.id, client_session_id=None, at=at,
    )
    future = behavior.create_session(
        server_id=server.id, user_id=user.id, client_session_id=None, at=at + timedelta(hours=2),
    )
    matched = resolve_session(
        behavior, user, client_session_id=None, occurred_at=at + timedelta(minutes=30),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    older = resolve_session(
        behavior, user, client_session_id=None, occurred_at=at - timedelta(minutes=1),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    assert matched.id == historical.id
    assert older.id not in {historical.id, future.id}
    assert future.last_activity_at == at + timedelta(hours=2)


def test_concurrent_late_playback_creates_one_historical_session(
    session: Session, engine: Engine,
) -> None:
    server, user, _track = _seed(session)
    at = datetime(2026, 8, 14, tzinfo=timezone.utc)
    BehaviorRepository(session).create_session(
        server_id=server.id, user_id=user.id, client_session_id=None, at=at + timedelta(hours=2),
    )
    session.commit()
    barrier = Barrier(2)

    def create(_index):
        with Session(engine) as worker:
            worker_user = worker.get(User, user.id)
            barrier.wait(timeout=10)
            row = resolve_session(
                BehaviorRepository(worker), worker_user, client_session_id=None, occurred_at=at,
                event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
            )
            result = row.id
            worker.commit()
            return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(create, (0, 1)))
    assert ids[0] == ids[1]
    assert session.scalar(
        select(func.count()).select_from(ListeningSession).where(ListeningSession.user_id == user.id)
    ) == 2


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


def _shown(session: Session, server, user, track, requested) -> RecommendationOutcome:
    request = persist_recommendation(
        session,
        server_id=server.id,
        user_id=user.id,
        recommendation_type=RecommendationType.HOME,
        impressions=[ImpressionDraft(track_id=track.id, position=0, score=0.8)],
        requested_at=requested,
    )
    session.commit()
    return session.scalar(
        select(RecommendationOutcome)
        .join(RecommendationImpression)
        .where(RecommendationImpression.recommendation_request_id == request.id)
    )


def _request_id(session: Session, outcome: RecommendationOutcome) -> str:
    return str(session.get(RecommendationImpression, outcome.impression_id).recommendation_request_id)


def test_settled_outcome_is_recomputed_only_when_its_inputs_change(session: Session) -> None:
    server, user, track = _seed(session)
    requested = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
    outcome = _shown(session, server, user, track, requested)
    first = datetime.now(timezone.utc)
    recompute_outcomes(session, Settings(), now=first)
    assert outcome.outcome_status == OutcomeStatus.TRAINING_READY.value

    recompute_outcomes(session, Settings(), now=first + timedelta(seconds=1))
    assert outcome.updated_at == first
    recompute_outcomes(session, Settings(), now=first + timedelta(seconds=2), full=True, batch_size=1)
    assert outcome.updated_at == first + timedelta(seconds=2)
    assert outcome.played is False

    # A listen reported long after the outcome became training-ready, e.g. from an offline client.
    body = _payload(
        user, track, eventType="PLAY_COMPLETE", positionMs=180000,
        recommendation={"requestId": _request_id(session, outcome), "position": 0},
    )
    assert _client_for(user).post("/api/v1/events", json=body).status_code == 200
    recompute_outcomes(session, Settings(), now=datetime.now(timezone.utc))
    assert outcome.played is True
    assert outcome.completed is True


def test_outcome_is_revisited_when_its_session_grows_to_cover_a_stored_listen(session: Session) -> None:
    server, user, track = _seed(session)
    requested = datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc)
    listening = BehaviorRepository(session).create_session(
        server_id=server.id, user_id=user.id, client_session_id=None, at=requested,
    )
    outcome = _shown(session, server, user, track, requested)
    impression = session.get(RecommendationImpression, outcome.impression_id)
    session.get(RecommendationRequest, impression.recommendation_request_id).session_id = listening.id
    BehaviorRepository(session).insert_listening_event(
        user_id=user.id, server_id=server.id, track_id=track.id,
        event_type=ListeningEventType.PLAY_COMPLETE.value,
        occurred_at=requested + timedelta(minutes=45), source="jellyfy-mobile",
        source_event_id=uuid4().hex, position_ms=180000, duration_ms=180000,
    )
    session.commit()
    first = datetime.now(timezone.utc)
    recompute_outcomes(session, Settings(), now=first)
    assert outcome.played is False

    listening.last_activity_at = datetime.now(timezone.utc)
    session.commit()
    recompute_outcomes(session, Settings(), now=datetime.now(timezone.utc))
    assert outcome.played is True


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
