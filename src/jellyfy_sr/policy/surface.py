"""Surface-specific post-rank boosts. Candidate quotas stay recall-only."""

from __future__ import annotations

from jellyfy_sr.config import SURFACE_WEIGHTS
from jellyfy_sr.domain.candidate import METADATA
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.diversity import ScoredCandidate


def apply_surface(
    items: list[ScoredCandidate],
    surface: RecommendationType,
    surface_weights: dict[str, dict[str, float]] = SURFACE_WEIGHTS,
) -> list[ScoredCandidate]:
    weights = surface_weights.get(surface.value, {})
    if not weights:
        return items
    for item in items:
        boost = 0.0
        for name, weight in weights.items():
            boost += weight * _signal(item, name)
        item.relevance = max(0.0, min(1.0, item.relevance + boost))
        item.final = item.relevance
    return items


def _signal(item: ScoredCandidate, name: str) -> float:
    features: FeatureVector = item.features
    if features.is_available(name):
        return features.usable(name)
    if name == "queryMatchSimilarity" and METADATA in item.candidate.sources:
        return float(item.candidate.source_scores.get(METADATA, 0.0))
    if name == "fromPersonal":
        return features.get(name)
    return 0.0
