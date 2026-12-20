"""Hybrid blend of learned rank scores and the deterministic baseline."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from jellyfy_sr.config import Settings
from jellyfy_sr.domain.recommendation import FEATURE_SCHEMA_VERSION
from jellyfy_sr.features.schema import encode_base, encode_ranker
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.bundle import ModelBundle, bundle_complete, load_bundle
from jellyfy_sr.models.ranker import minmax_normalize, predict_ranker

log = logging.getLogger(__name__)

_cache: tuple[str, float, "HybridScorer"] | None = None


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
    def try_load(cls, directory: Path) -> HybridScorer | None:
        if not bundle_complete(directory):
            return None
        try:
            bundle = load_bundle(directory)
        except Exception:
            log.exception("Unable to load model bundle at %s", directory)
            return None
        if bundle.feature_schema_version != FEATURE_SCHEMA_VERSION:
            log.warning(
                "Active bundle %s feature schema %s != %s; using baseline",
                bundle.model_version,
                bundle.feature_schema_version,
                FEATURE_SCHEMA_VERSION,
            )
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
        return minmax_normalize(np.asarray(raw, dtype=np.float64)).tolist()


def reset_scorer_cache() -> None:
    global _cache
    _cache = None


def get_scorer(settings: Settings) -> HybridScorer | None:
    global _cache
    active = Path(settings.training.models_dir) / "active"
    manifest = active / "manifest.json"
    if not manifest.is_file():
        _cache = None
        return None
    try:
        mtime = manifest.stat().st_mtime
        key = str(manifest.resolve())
    except OSError:
        _cache = None
        return None
    if _cache is not None and _cache[0] == key and _cache[1] == mtime:
        return _cache[2]
    scorer = HybridScorer.try_load(active)
    _cache = (key, mtime, scorer) if scorer is not None else None
    return scorer
