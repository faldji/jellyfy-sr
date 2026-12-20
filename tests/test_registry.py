from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.db.models import ModelVersion
from jellyfy_sr.domain.recommendation import ModelStatus
from jellyfy_sr.models.bundle import copy_bundle, save_bundle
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


def _trained_bundle(tmp_path: Path):
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path), random_seed=42, oof_folds=3))
    bundle, metrics, _ = train_bundle(make_examples(n_requests=18, n_items=4), settings)
    return bundle, metrics, settings


def test_incomplete_bundle_is_rejected(tmp_path: Path, session: Session) -> None:
    bundle, metrics, settings = _trained_bundle(tmp_path)
    bundle.model_version = "2026-08-14-001"
    path = save_bundle(bundle, tmp_path)
    registry = ModelRegistry(session, settings)
    registry.record(
        version=bundle.model_version,
        status=ModelStatus.EVALUATED,
        artifact_path=str(path),
        metrics=metrics,
        examples=10,
    )
    (path / "ranker.txt").unlink()
    result = registry.promote(bundle.model_version)
    assert result.promoted is False
    assert "incomplete" in result.reason
    row = session.scalar(select(ModelVersion).where(ModelVersion.version == bundle.model_version))
    assert row is not None
    assert row.status == ModelStatus.REJECTED.value


def test_worse_model_rejected_and_rollback_restores_previous(tmp_path: Path, session: Session) -> None:
    bundle, metrics, settings = _trained_bundle(tmp_path)
    bundle.model_version = "2026-08-14-001"
    path_a = save_bundle(bundle, tmp_path)
    bundle.model_version = "2026-08-14-002"
    path_b = tmp_path / "versions" / "2026-08-14-002"
    copy_bundle(path_a, path_b)
    (path_b / "manifest.json").write_text((path_a / "manifest.json").read_text().replace("2026-08-14-001", "2026-08-14-002"))

    registry = ModelRegistry(session, settings)
    better = {**metrics, "ndcg_at_10": 0.70, "test": {**(metrics.get("test") or {}), "ndcg_at_10": 0.70}}
    worse = {**metrics, "ndcg_at_10": 0.40, "test": {**(metrics.get("test") or {}), "ndcg_at_10": 0.40}}
    registry.record(version="2026-08-14-001", status=ModelStatus.EVALUATED, artifact_path=str(path_a), metrics=better)
    registry.record(version="2026-08-14-002", status=ModelStatus.EVALUATED, artifact_path=str(path_b), metrics=worse)

    first = registry.promote("2026-08-14-001")
    assert first.promoted is True
    rejected = registry.promote("2026-08-14-002")
    assert rejected.promoted is False
    active = registry.active()
    assert active is not None
    assert active.version == "2026-08-14-001"

    # Force-install a worse successor so rollback has somewhere to return from.
    forced = registry.promote("2026-08-14-002", force=True)
    assert forced.promoted is True
    rolled = registry.rollback()
    assert rolled.promoted is True
    assert rolled.version == "2026-08-14-001"
    assert (tmp_path / "active" / "manifest.json").is_file()
