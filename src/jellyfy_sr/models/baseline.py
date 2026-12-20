"""Deterministic v0.1 baseline ranker."""

from __future__ import annotations

from jellyfy_sr.features.vector import FeatureVector


def baseline_score(features: FeatureVector, *, recent_exposure_penalty: float = 0.03) -> float:
    taste = max(features.usable("longTermTasteSimilarity"), features.usable("recentTasteSimilarity"))
    session = features.usable("sessionSimilarity")
    artist = features.usable("artistSimilarity")
    audio = features.usable("audioSimilarity")
    collaborative = max(
        features.usable("trackCFSimilarity"),
        features.usable("userCFSimilarity"),
        features.usable("artistCFSimilarity"),
    )
    metadata = features.usable("metadataSimilarity")
    familiarity = min(1.0, features.get("userTrack.playCount") / 10.0)
    if features.get("userTrack.favorite") >= 1.0:
        familiarity = max(familiarity, 0.7)
    novelty = features.get("novelty")
    agreement = features.get("generatorAgreement")

    base = (
        0.22 * taste
        + 0.18 * session
        + 0.15 * artist
        + 0.15 * audio
        + 0.10 * collaborative
        + 0.05 * metadata
        + 0.05 * familiarity
        + 0.05 * novelty
        + 0.05 * agreement
    )
    skip = features.usable("userTrack.skipRate")
    repetition = min(1.0, features.get("userTrack.recentPlayCount", 0.0) / 5.0)
    if not features.is_available("userTrack.recentPlayCount"):
        repetition = min(1.0, features.get("userTrack.playCount") / 15.0)
    exposure = min(1.0, features.get("userExposure") / 8.0)
    score = base - 0.20 * skip - 0.10 * repetition - recent_exposure_penalty * exposure
    return max(0.0, min(1.0, score))
