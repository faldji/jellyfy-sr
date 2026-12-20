"""Surface-specific post-rank boosts. Quotas stay recall-only (§38 / §58.8)."""

from __future__ import annotations

from jellyfy_sr.domain.candidate import METADATA
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.policy.diversity import ScoredCandidate

# Small additives so they cannot drown hybrid/baseline relevance.
SURFACE_WEIGHTS: dict[RecommendationType, dict[str, float]] = {
    RecommendationType.HOME: {
        "longTermTasteSimilarity": 0.08,
        "recentTasteSimilarity": 0.04,
        "fromPersonal": 0.04,
    },
    RecommendationType.NEXT: {
        "sessionSimilarity": 0.16,
        "previousTrackSimilarity": 0.08,
        "audioSimilarity": 0.08,
        "artistContinuity": 0.05,
    },
    RecommendationType.SEARCH: {
        "metadataSimilarity": 0.22,
    },
    RecommendationType.DISCOVER: {
        "novelty": 0.10,
        "explorationValue": 0.06,
        "uncertainty": 0.04,
    },
    RecommendationType.TRACK_RADIO: {
        "audioSimilarity": 0.14,
        "artistSimilarity": 0.06,
        "sessionSimilarity": 0.04,
    },
    RecommendationType.ARTIST_RADIO: {
        "artistSimilarity": 0.16,
        "albumSimilarity": 0.04,
    },
    RecommendationType.ALBUM_RADIO: {
        "albumSimilarity": 0.14,
        "artistSimilarity": 0.08,
        "sessionSimilarity": 0.04,
    },
    RecommendationType.SIMILAR_TRACK: {
        "audioSimilarity": 0.12,
        "metadataSimilarity": 0.08,
    },
    RecommendationType.SIMILAR_ARTIST: {
        "artistSimilarity": 0.16,
        "metadataSimilarity": 0.05,
    },
}


def apply_surface(items: list[ScoredCandidate], surface: RecommendationType) -> list[ScoredCandidate]:
    weights = SURFACE_WEIGHTS.get(surface, {})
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
    if name == "metadataSimilarity":
        return float(item.candidate.source_percentiles.get(METADATA, 0.0))
    if name == "fromPersonal":
        return features.get(name)
    return 0.0
