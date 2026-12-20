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


def test_get_scorer_falls_back_when_active_bundle_absent(tmp_path: Path) -> None:
    reset_scorer_cache()
    settings = Settings(training=TrainingSettings(models_dir=str(tmp_path)))
    assert get_scorer(settings) is None
