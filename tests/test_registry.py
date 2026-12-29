from __future__ import annotations

from collections.abc import Generator
from contextlib import nullcontext
from datetime import timedelta
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.db.models import ModelVersion
from jellyfy_sr.domain.recommendation import ModelStatus
from jellyfy_sr.models.bundle import save_bundle
from jellyfy_sr.models.hybrid import get_scorer
from jellyfy_sr.models.registry import ModelRegistry
from jellyfy_sr.training.train import run_train, train_bundle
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
    shutil.copytree(path_a, path_b)
    (path_b / "manifest.json").write_text((path_a / "manifest.json").read_text().replace("2026-08-14-001", "2026-08-14-002"))

    registry = ModelRegistry(session, settings)
    test_metrics = {**(metrics.get("test") or {}), "relevant_items": 20}
    better = {**metrics, "ndcg_at_10": 0.70, "test": {**test_metrics, "ndcg_at_10": 0.70}}
    worse = {**metrics, "ndcg_at_10": 0.40, "test": {**test_metrics, "ndcg_at_10": 0.40}}
    registry.record(version="2026-08-14-001", status=ModelStatus.EVALUATED, artifact_path=str(path_a), metrics=better)
    registry.record(version="2026-08-14-002", status=ModelStatus.EVALUATED, artifact_path=str(path_b), metrics=worse)

    first = registry.promote("2026-08-14-001")
    assert first.promoted is True
    active = registry.active()
    candidate = registry.get("2026-08-14-002")
    candidate.metrics = {
        **worse,
        "active_comparison": {
            "active_id": str(active.id),
            "active_activated_at": active.activated_at.isoformat(),
            "candidate": worse["test"],
            "active": better["test"],
        },
    }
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
    assert registry.active().artifact_path == str(path_a)
    assert not (tmp_path / "active").exists()


def test_promotion_requires_comparison_with_current_activation(tmp_path: Path, session: Session) -> None:
    bundle, metrics, settings = _trained_bundle(tmp_path)
    registry = ModelRegistry(session, settings)
    versions = [f"comparison-{uuid4().hex}" for _ in range(2)]
    for version in versions:
        bundle.model_version = version
        path = save_bundle(bundle, tmp_path)
        registry.record(version=version, status=ModelStatus.EVALUATED, artifact_path=str(path), metrics=metrics)
    assert registry.promote(versions[0], force=True).promoted
    current = registry.active()
    candidate = registry.get(versions[1])
    assert not registry.promote(versions[1]).promoted
    candidate.metrics = {
        **metrics,
        "active_comparison": {
            "active_id": str(current.id),
            "active_activated_at": "stale",
            "candidate": {"ndcg_at_10": 0.9, "relevant_items": 20},
            "active": {"ndcg_at_10": 0.8, "relevant_items": 20},
        },
    }
    assert not registry.promote(versions[1]).promoted
    comparison = dict(candidate.metrics["active_comparison"])
    comparison["active_activated_at"] = current.activated_at.isoformat()
    comparison["active"] = {"ndcg_at_10": 0.8, "relevant_items": 19}
    candidate.metrics = {**metrics, "active_comparison": comparison}
    assert not registry.promote(versions[1]).promoted
    comparison = {**comparison, "active": {"ndcg_at_10": 0.8, "relevant_items": 20}}
    candidate.metrics = {**metrics, "active_comparison": comparison}
    assert not registry.promote(versions[1]).promoted
    comparison = {
        **comparison,
        "candidate": {
            "ndcg_at_10": 0.9, "relevant_items": 20, "items": 100,
            "skip_rate": 0.20, "completion_rate": 0.8,
        },
        "active": {
            "ndcg_at_10": 0.8, "relevant_items": 20, "items": 100,
            "skip_rate": 0.10, "completion_rate": 0.8,
        },
    }
    candidate.metrics = {**metrics, "active_comparison": comparison}
    assert not registry.promote(versions[1]).promoted
    assert registry.active().version == versions[0]
    comparison = {
        **comparison,
        "candidate": {**comparison["candidate"], "skip_rate": 0.10},
    }
    candidate.metrics = {**metrics, "active_comparison": comparison}
    assert registry.promote(versions[1]).promoted


def test_training_records_comparison_on_same_future_holdout(
    tmp_path: Path, session: Session, monkeypatch,
) -> None:
    bundle, _, settings = _trained_bundle(tmp_path)
    bundle.model_version = f"current-{uuid4().hex}"
    path = save_bundle(bundle, tmp_path)
    registry = ModelRegistry(session, settings)
    registry.record(version=bundle.model_version, status=ModelStatus.EVALUATED, artifact_path=str(path))
    assert registry.promote(bundle.model_version, force=True).promoted
    active = registry.active()
    examples = make_examples(n_requests=100, n_items=4)
    start = examples[0].requested_at
    for example in examples:
        example.requested_at = active.activated_at + timedelta(days=1) + (example.requested_at - start)
    monkeypatch.setattr("jellyfy_sr.training.train.session_scope", lambda: nullcontext(session))
    monkeypatch.setattr("jellyfy_sr.training.train.settings_for_session", lambda _session, settings: settings)
    monkeypatch.setattr("jellyfy_sr.training.train.build_dataset", lambda _session, _settings: examples)
    monkeypatch.setattr("jellyfy_sr.jobs.outcomes.run_outcomes", lambda **_kwargs: None)

    report = run_train(settings, promote=True)

    comparison = report.metrics["active_comparison"]
    assert comparison["active_id"] == str(active.id)
    assert comparison["candidate"]["relevant_items"] >= settings.training.minimum_relevant_listens
    assert comparison["active"]["relevant_items"] == comparison["candidate"]["relevant_items"]
    assert registry.get(report.bundle_id).metrics["active_comparison"] == comparison


def test_invalid_bundle_cannot_replace_active_even_when_forced(tmp_path: Path, session: Session) -> None:
    bundle, metrics, settings = _trained_bundle(tmp_path)
    bundle.model_version = f"good-{uuid4().hex}"
    good_path = save_bundle(bundle, tmp_path)
    registry = ModelRegistry(session, settings)
    registry.record(version=bundle.model_version, status=ModelStatus.EVALUATED, artifact_path=str(good_path))
    assert registry.promote(bundle.model_version, force=True).promoted

    bad_version = f"bad-{uuid4().hex}"
    bad_path = tmp_path / "versions" / bad_version
    shutil.copytree(good_path, bad_path)
    manifest_path = bad_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["modelVersion"] = bad_version
    manifest["candidateSchemaVersion"] += 1
    manifest_path.write_text(json.dumps(manifest))
    registry.record(version=bad_version, status=ModelStatus.EVALUATED, artifact_path=str(bad_path), metrics=metrics)
    result = registry.promote(bad_version, force=True)
    assert not result.promoted
    assert "candidate schema" in result.reason
    assert registry.active().version == bundle.model_version


def test_unloadable_active_is_replaced_only_by_a_model_beating_baseline(
    tmp_path: Path, session: Session,
) -> None:
    bundle, metrics, settings = _trained_bundle(tmp_path)
    registry = ModelRegistry(session, settings)
    old, new = f"old-{uuid4().hex}", f"new-{uuid4().hex}"
    for version in (old, new):
        bundle.model_version = version
        path = save_bundle(bundle, tmp_path)
        registry.record(version=version, status=ModelStatus.EVALUATED, artifact_path=str(path), metrics=metrics)
    assert registry.promote(old, force=True).promoted
    manifest_path = tmp_path / "versions" / old / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["featureSchemaVersion"] -= 1
    manifest_path.write_text(json.dumps(manifest))
    candidate = registry.get(new)
    candidate.metrics = {key: value for key, value in metrics.items() if key != "baseline_comparison"}
    refused = registry.promote(new)
    assert not refused.promoted
    assert "no baseline comparison" in refused.reason


    measured = {"relevant_items": 20, "items": 100, "skip_rate": 0.1, "completion_rate": 0.8}
    worse = {**measured, "ndcg_at_10": 0.4}
    better = {**measured, "ndcg_at_10": 0.9}
    candidate.metrics = {**metrics, "baseline_comparison": {"candidate": worse, "baseline": better}}
    assert not registry.promote(new).promoted
    assert registry.active().version == old

    candidate.status = ModelStatus.EVALUATED.value
    candidate.metrics = {**metrics, "baseline_comparison": {"candidate": better, "baseline": worse}}
    assert registry.promote(new).promoted
    assert registry.active().version == new
    target = registry._rollback_target(exclude=new)
    assert target is None or target.version != old


def test_promotions_follow_transaction_commit_and_rollback(tmp_path: Path, engine: Engine) -> None:
    bundle, _, settings = _trained_bundle(tmp_path)
    version_a = f"atomic-{uuid4().hex}-a"
    version_b = f"atomic-{uuid4().hex}-b"
    bundle.model_version = version_a
    path_a = save_bundle(bundle, tmp_path)
    bundle.model_version = version_b
    path_b = save_bundle(bundle, tmp_path)

    writer = Session(engine, expire_on_commit=False)
    reader = Session(engine, expire_on_commit=False)
    try:
        registry = ModelRegistry(writer, settings)
        registry.record(version=version_a, status=ModelStatus.EVALUATED, artifact_path=str(path_a))
        registry.record(version=version_b, status=ModelStatus.EVALUATED, artifact_path=str(path_b))
        assert registry.promote(version_a, force=True).promoted
        writer.commit()
        assert get_scorer(settings, reader).model_version == version_a

        assert registry.promote(version_b, force=True).promoted
        assert get_scorer(settings, reader).model_version == version_a
        writer.rollback()
        assert get_scorer(settings, reader).model_version == version_a

        assert registry.promote(version_b, force=True).promoted
        writer.commit()
        assert get_scorer(settings, reader).model_version == version_b
    finally:
        writer.rollback()
        for version in (version_a, version_b):
            row = registry.get(version)
            if row is not None:
                row.status = ModelStatus.RETIRED.value
        writer.commit()
        reader.close()
        writer.close()


def test_concurrent_promotions_leave_one_committed_active(tmp_path: Path, engine: Engine) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    bundle, _, settings = _trained_bundle(tmp_path)
    versions = [f"concurrent-{uuid4().hex}" for _ in range(2)]
    with Session(engine, expire_on_commit=False) as setup:
        registry = ModelRegistry(setup, settings)
        for version in versions:
            bundle.model_version = version
            path = save_bundle(bundle, tmp_path)
            registry.record(version=version, status=ModelStatus.EVALUATED, artifact_path=str(path))
        setup.commit()

    barrier = threading.Barrier(2)

    def promote(version: str) -> bool:
        with Session(engine, expire_on_commit=False) as writer:
            barrier.wait(timeout=10)
            result = ModelRegistry(writer, settings).promote(version, force=True)
            writer.commit()
            return result.promoted

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(promote, versions)) == [True, True]
        with Session(engine) as check:
            active = list(check.scalars(select(ModelVersion).where(ModelVersion.status == "ACTIVE")))
            assert len(active) == 1
            assert active[0].version in versions
    finally:
        with Session(engine) as cleanup:
            for row in cleanup.scalars(select(ModelVersion).where(ModelVersion.version.in_(versions))):
                row.status = ModelStatus.RETIRED.value
            cleanup.commit()
