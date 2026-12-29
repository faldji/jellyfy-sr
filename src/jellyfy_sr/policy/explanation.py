"""Deterministic explanations from features and candidate provenance."""

from __future__ import annotations

from jellyfy_sr.domain.candidate import (
    ARTIST_SIMILARITY,
    AUDIO_SIMILARITY,
    EXPLORATION,
    PERSONAL,
    SESSION,
    TASTE,
    Candidate,
)
from jellyfy_sr.features.vector import FeatureVector

_RULES: tuple[tuple[str, str, str], ...] = (
    (TASTE, "similar_taste", "longTermTasteSimilarity"),
    (ARTIST_SIMILARITY, "similar_artist", "artistSimilarity"),
    (AUDIO_SIMILARITY, "similar_audio", "audioSimilarity"),
    (SESSION, "fits_session", "sessionSimilarity"),
    (PERSONAL, "rediscovery", "userTrack.playCount"),
    (EXPLORATION, "discover", "novelty"),
)


def explain(candidate: Candidate, features: FeatureVector) -> dict[str, float | str]:
    best_type = "discover"
    best_score = -1.0
    for source, reason_type, feature_name in _RULES:
        if source not in candidate.sources and not features.is_available(feature_name):
            continue
        score = candidate.source_percentiles.get(source, 0.0)
        if features.is_available(feature_name):
            score = max(score, features.get(feature_name) if feature_name != "userTrack.playCount" else min(1.0, features.get(feature_name) / 5.0))
        if score > best_score:
            best_score = score
            best_type = reason_type
    reason: dict[str, float | str] = {"type": best_type}
    for key in ("artistSimilarity", "audioSimilarity", "sessionSimilarity", "longTermTasteSimilarity"):
        if features.is_available(key) or features.get(key):
            public = "tasteSimilarity" if key == "longTermTasteSimilarity" else key
            reason[public] = round(features.get(key), 4)
    return reason
