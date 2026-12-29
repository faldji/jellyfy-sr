from __future__ import annotations

from pathlib import Path

import pytest

from jellyfy_sr.config import Settings, TrainingSettings
from jellyfy_sr.models.hybrid import HybridScorer, get_scorer, hybrid_score, reset_scorer_cache


def test_hybrid_blend_matches_spec() -> None:
    assert hybrid_score(1.0, 0.0, 0.70) == 0.70
    assert hybrid_score(0.0, 1.0, 0.70) == pytest.approx(0.30)
    assert hybrid_score(0.5, 0.5, 0.70) == 0.5


def test_missing_artifacts_do_not_load() -> None:
    assert HybridScorer.try_load(Path("/tmp/jellyfy-missing-bundle")) is None


def test_get_scorer_falls_back_when_active_bundle_absent(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import Mock

    from sqlalchemy.orm import Session

    reset_scorer_cache()
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path)))
    monkeypatch.setattr("jellyfy_sr.models.hybrid.active_model", lambda _session: None)
    assert get_scorer(settings, Mock(spec=Session)) is None


def test_failed_load_is_cached_until_reset(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "manifest.json").write_text("{}")
    attempts = []
    row = type("Row", (), {"version": "broken"})()
    monkeypatch.setattr("jellyfy_sr.models.hybrid.active_model", lambda _session: row)
    monkeypatch.setattr(
        "jellyfy_sr.models.hybrid.model_artifact_path", lambda _root, _row: tmp_path / "bundle"
    )
    monkeypatch.setattr(HybridScorer, "try_load", lambda *_args, **_kwargs: attempts.append(1))
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path)))
    reset_scorer_cache()
    assert get_scorer(settings, None) is None
    assert get_scorer(settings, None) is None
    assert len(attempts) == 1
    reset_scorer_cache()
    assert get_scorer(settings, None) is None
    assert len(attempts) == 2
    reset_scorer_cache()


def test_incompatible_sklearn_bundle_falls_back_to_baseline(tmp_path: Path, monkeypatch, caplog) -> None:
    import warnings

    from sklearn.exceptions import InconsistentVersionWarning

    from jellyfy_sr.models import bundle

    for name in bundle.ARTIFACT_NAMES:
        (tmp_path / name).write_text('{"modelVersion": "test"}' if name == "manifest.json" else "")

    def incompatible_load(_path):
        warnings.warn(
            InconsistentVersionWarning(
                estimator_name="LogisticRegression",
                current_sklearn_version="2.0",
                original_sklearn_version="1.0",
            )
        )

    monkeypatch.setattr(bundle.joblib, "load", incompatible_load)
    assert HybridScorer.try_load(tmp_path) is None
    assert "Unable to load model bundle" in caplog.text
