"""Deterministic v0.1 baseline ranker."""

from __future__ import annotations

from jellyfy_sr.config import BASELINE_WEIGHTS
from jellyfy_sr.features.vector import FeatureVector


def baseline_score(
    features: FeatureVector,
    *,
    recent_exposure_penalty: float = 0.03,
    weights: dict[str, float] = BASELINE_WEIGHTS,
) -> float:
    taste = max(features.usable("longTermTasteSimilarity"), features.usable("recentTasteSimilarity"))
    session = features.usable("sessionSimilarity")
    artist = features.usable("artistSimilarity")
    audio = features.usable("audioSimilarity")
    metadata_groups = (
        ("genreSimilarity", "tagSimilarity", "titleSimilarity"),
        ("yearSimilarity", "decadeSimilarity"),
    )
    available_metadata = [
        max(features.usable(name) for name in group if features.is_available(name))
        for group in metadata_groups
        if any(features.is_available(name) for name in group)
    ]
    metadata = (
        sum(available_metadata) / len(available_metadata)
        if available_metadata
        else features.usable("metadataSimilarity")
    )
    familiarity = min(1.0, features.get("userTrack.playCount") / 10.0)
    if features.get("userTrack.favorite") >= 1.0:
        familiarity = max(familiarity, 0.7)
    novelty = features.get("novelty")
    agreement = features.get("generatorAgreement")

    base = (
        weights["taste"] * taste
        + weights["session"] * session
        + weights["artist"] * artist
        + weights["audio"] * audio
        + weights["metadata"] * metadata
        + weights["familiarity"] * familiarity
        + weights["novelty"] * novelty
        + weights["agreement"] * agreement
    )
    skip = features.usable("userTrack.skipRate")
    repetition = min(1.0, features.get("userTrack.recentPlayCount", 0.0) / 5.0)
    if not features.is_available("userTrack.recentPlayCount"):
        repetition = min(1.0, features.get("userTrack.playCount") / 15.0)
    exposure = min(1.0, features.get("userExposure") / 8.0)
    score = base - 0.20 * skip - 0.10 * repetition - recent_exposure_penalty * exposure
    return max(0.0, min(1.0, score))
