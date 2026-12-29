from __future__ import annotations

import tempfile
from collections.abc import Generator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.config import Settings, reset_settings_cache
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import (
    RecommendationCandidate,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
)
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.main import create_app
from jellyfy_sr.models.hybrid import reset_scorer_cache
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


def _client(user, monkeypatch, admin: str | None = "secret-admin") -> TestClient:
    # Do not score with whatever bundle happens to be in ./models.
    monkeypatch.setenv("JELLYFY_TRAINING__MODELS_DIR", tempfile.mkdtemp(prefix="jellyfy-models-"))
    if admin is not None:
        monkeypatch.setenv("JELLYFY_ADMIN__TOKEN", admin)
    reset_settings_cache()
    reset_engine()
    reset_scorer_cache()
    app = create_app()

    def override() -> AuthenticatedUser:
        return AuthenticatedUser(user=user, jellyfin_user_id=user.jellyfin_user_id)

    app.dependency_overrides[get_current_user] = override
    return TestClient(app)


def _seed(session: Session):
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"rec-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    t1 = repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    t2 = repo.upsert_track(server.id, f"t2-{suffix}", "Creep", artist_id=artist.id, genres=["rock"])
    t3 = repo.upsert_track(server.id, f"t3-{suffix}", "No Surprises", artist_id=artist.id, genres=["rock"])
    BehaviorRepository(session).upsert_user_track_state(user.id, t1.id, is_favorite=True, play_count=5)
    session.commit()
    return user, t1, t2, t3


def test_home_returns_safe_public_body(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch)
    response = client.get("/api/v1/recommendations", params={"limit": 5})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"requestId", "modelVersion", "recommendations"}
    assert body["modelVersion"] == "baseline-v0.1"
    for item in body["recommendations"]:
        assert set(item) == {"trackId", "score", "reason"}
        assert 0.0 <= item["score"] <= 1.0
        assert "mediaPath" not in item
        assert "media_path" not in item["reason"]
        assert "type" in item["reason"]
    request = session.get(RecommendationRequest, body["requestId"])
    assert request is not None
    assert request.candidate_pool_recorded_at == request.requested_at
    candidates = session.scalars(
        select(RecommendationCandidate).where(
            RecommendationCandidate.recommendation_request_id == request.id
        )
    ).all()
    assert candidates
    assert all(candidate.candidate_sources for candidate in candidates)
    impressions = session.scalars(
        select(RecommendationImpression).where(
            RecommendationImpression.recommendation_request_id == request.id
        )
    ).all()
    assert len(impressions) == len(body["recommendations"])


def test_same_state_is_deterministic(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    # Each response is recorded as shown, which fatigue would otherwise count.
    monkeypatch.setenv("JELLYFY_RECOMMENDATION__FATIGUE_PENALTY", "0")
    client = _client(user, monkeypatch)
    first = client.get("/api/v1/recommendations", params={"limit": 5}).json()
    second = client.get("/api/v1/recommendations", params={"limit": 5}).json()
    assert [item["trackId"] for item in first["recommendations"]] == [
        item["trackId"] for item in second["recommendations"]
    ]
    assert [item["score"] for item in first["recommendations"]] == [
        item["score"] for item in second["recommendations"]
    ]


def test_debug_requires_admin_token(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch, admin="secret-admin")
    created = client.get("/api/v1/recommendations", params={"limit": 2})
    request_id = created.json()["requestId"]
    denied = client.get(f"/api/v1/debug/recommendations/{request_id}")
    assert denied.status_code == 403
    allowed = client.get(
        f"/api/v1/debug/recommendations/{request_id}",
        headers={"X-Admin-Token": "secret-admin"},
    )
    assert allowed.status_code == 200
    payload = allowed.json()
    assert payload["requestId"] == request_id
    assert "items" in payload
    if payload["items"]:
        assert "sources" in payload["items"][0]
        assert "features" in payload["items"][0]


def test_training_uses_the_features_that_were_served(session: Session, monkeypatch) -> None:
    user, t1, *_ = _seed(session)
    client = _client(user, monkeypatch)
    body = client.get("/api/v1/recommendations/search", params={"query": "karma", "limit": 3}).json()
    request = session.get(RecommendationRequest, body["requestId"])
    served = request.context["features"][str(t1.id)]
    BehaviorRepository(session).upsert_user_track_state(user.id, t1.id, is_favorite=False, play_count=99)
    for outcome in session.scalars(
        select(RecommendationOutcome)
        .join(RecommendationImpression, RecommendationImpression.id == RecommendationOutcome.impression_id)
        .where(RecommendationImpression.recommendation_request_id == request.id)
    ):
        outcome.outcome_status = OutcomeStatus.TRAINING_READY.value
    session.commit()
    client.post(f"/api/v1/recommendations/{request.id}/displayed", json={"positions": [0, 1, 2]})
    session.expire_all()
    examples = [item for item in build_dataset(session, Settings()) if item.request_id == request.id]
    example = next(item for item in examples if item.track_id == t1.id)

    assert example.features.to_record() == served
    assert example.features.get("userTrack.playCount") == 5.0


def test_displayed_marks_only_the_callers_positions(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch)
    body = client.get("/api/v1/recommendations", params={"limit": 3}).json()

    response = client.post(f"/api/v1/recommendations/{body['requestId']}/displayed", json={"positions": [0, 1]})

    assert response.json() == {"updated": 2}
    session.expire_all()
    levels = {
        row.position: row.exposure_level
        for row in session.scalars(
            select(RecommendationImpression).where(
                RecommendationImpression.recommendation_request_id == body["requestId"]
            )
        )
    }
    assert [levels[position] for position in sorted(levels)][:3] == [1, 1, 0]
    assert client.post(f"/api/v1/recommendations/{uuid4()}/displayed", json={"positions": [0]}).status_code == 404


def test_playground_never_records_and_saved_weights_persist(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch)
    headers = {"X-Admin-Token": "secret-admin"}
    count = select(func.count()).select_from(RecommendationRequest).where(RecommendationRequest.user_id == user.id)
    body = {"userId": str(user.id), "surface": "HOME", "limit": 3, "weights": {"fatigue_penalty": 0.5}}

    response = client.post("/admin/api/playground", json=body, headers=headers)

    assert response.status_code == 200, response.text
    assert response.json()["items"]
    assert session.scalar(count) == 0
    bad = client.put("/admin/api/ranking", json={"unknown": 1}, headers=headers)
    assert bad.status_code == 422
    try:
        saved = client.put("/admin/api/ranking", json={"fatigue_penalty": 0.5}, headers=headers).json()
        assert saved["overridden"] is True
        assert client.get("/admin/api/ranking", headers=headers).json()["weights"]["fatigue_penalty"] == 0.5
    finally:
        assert client.delete("/admin/api/ranking", headers=headers).json()["overridden"] is False


def test_search_requires_query(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch)
    assert client.get("/api/v1/recommendations/search").status_code == 422
    response = client.get("/api/v1/recommendations/search", params={"query": "karma", "limit": 3})
    assert response.status_code == 200
    assert response.json()["modelVersion"] == "baseline-v0.1"
