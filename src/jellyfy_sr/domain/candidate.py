"""Shared candidate-generation contract."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from jellyfy_sr.domain.recommendation import RecommendationType

PERSONAL = "personal"
ARTIST_SIMILARITY = "artist_similarity"
METADATA = "metadata"
AUDIO_SIMILARITY = "audio_similarity"
TASTE = "taste"
SESSION = "session"
EXPLORATION = "exploration"


@dataclass
class RecommendationContext:
    user_id: uuid.UUID
    server_id: uuid.UUID
    surface: RecommendationType
    seed_track_id: uuid.UUID | None = None
    seed_artist_id: uuid.UUID | None = None
    seed_album_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    current_track_id: uuid.UUID | None = None
    limit: int = 20
    query: str | None = None


@dataclass
class Candidate:
    track_id: uuid.UUID
    source_scores: dict[str, float] = field(default_factory=dict)
    feature_scores: dict[str, float] = field(default_factory=dict)
    source_ranks: dict[str, int] = field(default_factory=dict)
    source_percentiles: dict[str, float] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)

    def merge(self, other: Candidate) -> Candidate:
        scores = {**self.source_scores, **other.source_scores}
        feature_scores = {**self.feature_scores, **other.feature_scores}
        ranks = {**self.source_ranks, **other.source_ranks}
        percentiles = {**self.source_percentiles, **other.source_percentiles}
        return Candidate(
            track_id=self.track_id,
            source_scores=scores,
            feature_scores=feature_scores,
            source_ranks=ranks,
            source_percentiles=percentiles,
            sources=self.sources | other.sources,
        )


def scored(track_id: uuid.UUID, source: str, score: float) -> Candidate:
    return Candidate(
        track_id=track_id,
        source_scores={source: float(score)},
        sources={source},
    )


def attach_ranks(candidates: list[Candidate], source: str) -> list[Candidate]:
    ordered = sorted(
        candidates,
        key=lambda item: (-item.source_scores.get(source, 0.0), str(item.track_id)),
    )
    count = len(ordered)
    denom = max(1, count - 1)
    for index, candidate in enumerate(ordered, start=1):
        candidate.source_ranks[source] = index
        candidate.source_percentiles[source] = 1.0 - ((index - 1) / denom)
    return ordered
