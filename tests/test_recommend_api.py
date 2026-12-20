from __future__ import annotations

import tempfile
from collections.abc import Generator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.config import reset_settings_cache
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import RecommendationImpression, RecommendationRequest
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.main import create_app
from jellyfy_sr.models.hybrid import reset_scorer_cache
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
    impressions = session.scalars(
        select(RecommendationImpression).where(
            RecommendationImpression.recommendation_request_id == request.id
        )
    ).all()
    assert len(impressions) == len(body["recommendations"])


def test_same_state_is_deterministic(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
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


def test_search_requires_query(session: Session, monkeypatch) -> None:
    user, *_ = _seed(session)
    client = _client(user, monkeypatch)
    assert client.get("/api/v1/recommendations/search").status_code == 422
    response = client.get("/api/v1/recommendations/search", params={"query": "karma", "limit": 3})
    assert response.status_code == 200
    assert response.json()["modelVersion"] == "baseline-v0.1"
