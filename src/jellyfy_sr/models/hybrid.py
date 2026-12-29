"""Hybrid blend of learned rank scores and the deterministic baseline."""

from __future__ import annotations

import logging
import time
from collections.abc import Hashable, Sequence
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings
from jellyfy_sr.features.schema import encode_base, encode_ranker
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.bundle import ModelBundle, bundle_complete, load_bundle, validate_deployable_bundle
from jellyfy_sr.models.ranker import minmax_normalize, minmax_normalize_by_group, predict_ranker
from jellyfy_sr.models.registry import active_model, model_artifact_path

log = logging.getLogger(__name__)

_cache: tuple[str, int, str, "HybridScorer | None", float] | None = None
_FAILED_LOAD_RETRY_SECONDS = 300.0


def smoke_test_bundle(bundle: ModelBundle) -> None:
    """Run one inference so a bundle that loads but cannot score is never activated."""
    scores = HybridScorer(bundle).learned_scores([FeatureVector(), FeatureVector()], baselines=[0.0, 1.0])
    if len(scores) != 2 or not np.isfinite(scores).all():
        raise ValueError("bundle failed the inference smoke test")


def hybrid_score(learned: float, baseline: float, blend_lambda: float) -> float:
    learned_n = max(0.0, min(1.0, float(learned)))
    baseline_n = max(0.0, min(1.0, float(baseline)))
    blend = max(0.0, min(1.0, float(blend_lambda)))
    return blend * learned_n + (1.0 - blend) * baseline_n


class HybridScorer:
    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle
        self.model_version = bundle.model_version
        self.feature_schema_version = bundle.feature_schema_version

    @classmethod
    def try_load(cls, directory: Path, *, expected_version: str | None = None) -> HybridScorer | None:
        if not bundle_complete(directory):
            log.warning("Model bundle at %s is incomplete", directory)
            return None
        try:
            bundle = load_bundle(directory)
            validate_deployable_bundle(bundle, expected_version or bundle.model_version)
        except Exception:
            log.exception("Unable to load model bundle at %s", directory)
            return None
        return cls(bundle)

    def learned_scores(
        self,
        features: list[FeatureVector],
        *,
        baselines: list[float],
        positions: list[float] | None = None,
        exposures: list[float] | None = None,
        impression_known: bool = False,
        group_ids: Sequence[Hashable] | None = None,
    ) -> list[float]:
        if not features:
            return []
        positions = positions or [0.0] * len(features)
        exposures = exposures or [0.0] * len(features)
        base_rows = [
            encode_base(
                vector,
                baseline_score=base,
                position=position,
                exposure_level=exposure,
                position_available=impression_known,
                exposure_available=impression_known,
            )
            for vector, base, position, exposure in zip(features, baselines, positions, exposures, strict=True)
        ]
        aux_matrix = self.bundle.preprocessing.aux.transform(base_rows)
        p_play = self.bundle.play.predict_proba(aux_matrix)
        p_skip = self.bundle.skip.predict_proba(aux_matrix)
        p_pref = self.bundle.preference.predict_proba(aux_matrix)
        rank_rows = [
            encode_ranker(row, p_play=float(play), p_skip=float(skip), p_preference=float(pref), aux_available=True)
            for row, play, skip, pref in zip(base_rows, p_play, p_skip, p_pref, strict=True)
        ]
        rank_matrix = self.bundle.preprocessing.ranker.transform(rank_rows)
        raw = predict_ranker(self.bundle.ranker, rank_matrix)
        normalized = (
            minmax_normalize(np.asarray(raw, dtype=np.float64))
            if group_ids is None
            else minmax_normalize_by_group(np.asarray(raw, dtype=np.float64), group_ids)
        )
        return normalized.tolist()


def reset_scorer_cache() -> None:
    global _cache
    _cache = None


def get_scorer(settings: Settings, session: Session) -> HybridScorer | None:
    global _cache
    row = active_model(session)
    if row is None:
        _cache = None
        return None
    try:
        directory = model_artifact_path(Path(settings.training.models_dir), row)
    except ValueError:
        log.exception("Active model %s has an invalid artifact path", row.version)
        _cache = None
        return None
    manifest = directory / "manifest.json"
    try:
        mtime = manifest.stat().st_mtime_ns
        key = str(manifest.resolve())
    except OSError:
        log.warning("Active model bundle %s is unavailable at %s", row.version, directory)
        _cache = None
        return None
    cached = _cache
    if cached is not None and cached[:3] == (key, mtime, row.version):
        if cached[3] is not None or time.monotonic() - cached[4] < _FAILED_LOAD_RETRY_SECONDS:
            return cached[3]
    scorer = HybridScorer.try_load(directory, expected_version=row.version)
    _cache = (key, mtime, row.version, scorer, time.monotonic())
    return scorer
