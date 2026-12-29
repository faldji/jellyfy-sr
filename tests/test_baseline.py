from __future__ import annotations

from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.baseline import baseline_score


def _features(**values: float) -> FeatureVector:
    vector = FeatureVector()
    for name, value in values.items():
        vector.set(name, value)
    return vector


def test_baseline_is_deterministic_and_bounded() -> None:
    features = _features(
        longTermTasteSimilarity=0.8,
        sessionSimilarity=0.4,
        artistSimilarity=0.7,
        audioSimilarity=0.2,
        trackCFSimilarity=0.3,
        metadataSimilarity=0.5,
        novelty=0.6,
        generatorAgreement=0.5,
    )
    features.set("userTrack.playCount", 2)
    features.set("userTrack.skipRate", 0.1)
    first = baseline_score(features)
    second = baseline_score(features)
    assert first == second
    assert 0.0 <= first <= 1.0


def test_unavailable_similarity_is_not_treated_as_evidence() -> None:
    empty = FeatureVector()
    empty.set("audioSimilarity", 0.0, available=False)
    empty.set("novelty", 1.0)
    empty.set("generatorAgreement", 0.2)
    present = FeatureVector()
    present.set("audioSimilarity", 0.0, available=True)
    present.set("novelty", 1.0)
    present.set("generatorAgreement", 0.2)
    # Both use 0 for audio, but availability is recorded for training.
    assert empty.is_available("audioSimilarity") is False
    assert present.is_available("audioSimilarity") is True
    assert baseline_score(empty) == baseline_score(present)
