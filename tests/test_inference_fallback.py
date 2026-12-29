from __future__ import annotations

from collections.abc import Generator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.config import Settings, TrainingSettings, reset_settings_cache
from jellyfy_sr.db.repositories import LibraryRepository
from jellyfy_sr.db.session import reset_engine
from jellyfy_sr.main import create_app
from jellyfy_sr.domain.recommendation import ModelStatus
from jellyfy_sr.models.bundle import save_bundle
from jellyfy_sr.models.hybrid import reset_scorer_cache
from jellyfy_sr.models.registry import ModelRegistry
from jellyfy_sr.training.train import train_bundle
from tests.conftest import require_database
from tests.test_training import make_examples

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


def _client(user, monkeypatch, models_dir: str) -> TestClient:
    monkeypatch.setenv("JELLYFY_TRAINING__MODELS_DIR", models_dir)
    monkeypatch.setenv("JELLYFY_ADMIN__TOKEN", "secret-admin")
    reset_settings_cache()
    reset_engine()
    reset_scorer_cache()
    app = create_app()

    def override() -> AuthenticatedUser:
        return AuthenticatedUser(user=user, jellyfin_user_id=user.jellyfin_user_id)

    app.dependency_overrides[get_current_user] = override
    return TestClient(app)


def test_recommendations_use_baseline_without_bundle(session: Session, monkeypatch, tmp_path) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"fb-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    session.commit()
    client = _client(user, monkeypatch, str(tmp_path))
    response = client.get("/api/v1/recommendations", params={"limit": 3})
    assert response.status_code == 200
    assert response.json()["modelVersion"] == "baseline-v0.1"


def test_recommendations_use_bundle_id_when_active(session: Session, monkeypatch, tmp_path) -> None:
    repo = LibraryRepository(session)
    suffix = uuid4().hex[:8]
    server = repo.upsert_server(f"act-{suffix}", "Home")
    user = repo.upsert_user(server.id, f"u-{suffix}")
    artist = repo.upsert_artist(server.id, f"ar-{suffix}", "Radiohead", genres=["rock"])
    repo.upsert_track(server.id, f"t1-{suffix}", "Karma Police", artist_id=artist.id, genres=["rock"])
    repo.upsert_track(server.id, f"t2-{suffix}", "Creep", artist_id=artist.id, genres=["rock"])
    session.commit()
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path), random_seed=42, oof_folds=3))
    bundle, _, _ = train_bundle(make_examples(n_requests=16, n_items=4), settings)
    bundle.model_version = "2026-08-14-009"
    version_dir = save_bundle(bundle, tmp_path)
    registry = ModelRegistry(session, settings)
    registry.record(version=bundle.model_version, status=ModelStatus.EVALUATED, artifact_path=str(version_dir))
    assert registry.promote(bundle.model_version, force=True).promoted
    session.commit()
    try:
        client = _client(user, monkeypatch, str(tmp_path))
        response = client.get("/api/v1/recommendations", params={"limit": 3})
        assert response.status_code == 200
        assert response.json()["modelVersion"] == "2026-08-14-009"
    finally:
        registry.get(bundle.model_version).status = ModelStatus.RETIRED.value
        session.commit()
