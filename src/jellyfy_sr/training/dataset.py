"""Training examples from matured recommendation outcomes and serving-time features."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, defer

from jellyfy_sr.config import Settings
from jellyfy_sr.db.models import (
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
    Track,
    User,
)
from jellyfy_sr.domain.candidate import Candidate
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.domain.recommendation import FEATURE_SCHEMA_VERSION
from jellyfy_sr.features.vector import FeatureVector
from jellyfy_sr.models.baseline import baseline_score
from jellyfy_sr.training.labels import (
    OutcomeVector,
    play_label,
    preference_label,
    skip_label,
    utility_label,
)


@dataclass
class TrainingExample:
    example_id: uuid.UUID
    request_id: uuid.UUID
    impression_id: uuid.UUID
    user_id: uuid.UUID
    track_id: uuid.UUID
    server_id: uuid.UUID
    session_id: uuid.UUID | None
    surface: str
    requested_at: datetime
    features: FeatureVector
    outcome: OutcomeVector
    utility: float
    play_target: int | None
    skip_target: int | None
    preference_target: int | None
    baseline_score: float
    position: int
    exposure_level: int
    candidate: Candidate
    jellyfin_track_id: str | None = None
    seed_type: str | None = None
    seed_id: uuid.UUID | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "exampleId": str(self.example_id),            "timestamp": self.requested_at.isoformat(),
            "requestId": str(self.request_id),
            "impressionId": str(self.impression_id),
            "userId": str(self.user_id),
            "trackId": str(self.track_id),
            "jellyfinTrackId": self.jellyfin_track_id,
            "sessionId": str(self.session_id) if self.session_id else None,
            "context": {"type": self.surface, "seedType": self.seed_type, "seedId": str(self.seed_id) if self.seed_id else None},
            "features": dict(self.features.values),
            "featureAvailability": dict(self.features.available),
            "outcome": {
                "played": int(self.outcome.played),
                "completionRatio": self.outcome.completion_ratio,
                "skipped": int(self.outcome.skipped),
                "favorited": int(self.outcome.favorited),
                "replayedSameSession": int(self.outcome.replayed_same_session),
                "replayedLater": int(self.outcome.replayed_later),
            },
            "utilityLabel": self.utility,
            "labels": {
                "play": self.play_target,
                "skip": self.skip_target,
                "preference": self.preference_target,
            },
            "baselineScore": self.baseline_score,
            "position": self.position,
            "exposureLevel": self.exposure_level,
        }


def candidate_from_impression(impression: RecommendationImpression) -> Candidate:
    sources = [str(item) for item in (impression.candidate_sources or [])]
    raw_scores = impression.candidate_scores or {}
    scores = {
        str(key): float(value)
        for key, value in raw_scores.items()
        if not str(key).startswith(("feature:", "rank:", "percentile:"))
    }
    feature_scores = {
        str(key)[len("feature:"):]: float(value)
        for key, value in raw_scores.items()
        if str(key).startswith("feature:")
    }
    source_ranks = {
        str(key)[len("rank:"):]: int(value)
        for key, value in raw_scores.items()
        if str(key).startswith("rank:")
    }
    source_percentiles = {
        str(key)[len("percentile:"):]: float(value)
        for key, value in raw_scores.items()
        if str(key).startswith("percentile:")
    }
    for source in sources:
        scores.setdefault(source, 0.0)
    return Candidate(
        track_id=impression.track_id,
        source_scores=scores,
        feature_scores=feature_scores,
        source_ranks=source_ranks,
        source_percentiles=source_percentiles,
        sources=set(sources),
    )


def outcome_from_row(outcome: RecommendationOutcome, *, exposure_level: int) -> OutcomeVector:
    return OutcomeVector(
        played=bool(outcome.played),
        completion_ratio=float(outcome.completion_ratio or 0.0),
        skipped=bool(outcome.skipped),
        skip_ratio=outcome.skip_ratio,
        completed=bool(outcome.completed),
        favorited=bool(outcome.favorited),
        replayed_same_session=bool(outcome.replayed_same_session),
        replayed_later=bool(outcome.replayed_later),
        play_seconds=float(outcome.play_seconds or 0.0),
        exposure_level=int(exposure_level),
    )


def logged_features(request: RecommendationRequest, track_id: uuid.UUID) -> FeatureVector | None:
    """Features saved at serving time, so training sees exactly what serving scored."""
    if request.feature_schema_version != FEATURE_SCHEMA_VERSION:
        return None
    record = (request.context or {}).get("features", {}).get(str(track_id))
    return FeatureVector.from_record(record) if record else None


def was_seen(outcome: OutcomeVector) -> bool:
    """A recommendation the user never saw or touched says nothing about their taste."""
    return outcome.exposure_level > 0 or bool(
        outcome.played
        or outcome.skipped
        or outcome.completed
        or outcome.favorited
        or outcome.replayed_same_session
        or outcome.replayed_later
    )


def build_dataset(session: Session, settings: Settings) -> list[TrainingExample]:
    stmt = (
        select(RecommendationRequest, RecommendationImpression, RecommendationOutcome, Track)
        .join(
            RecommendationImpression,
            RecommendationImpression.recommendation_request_id == RecommendationRequest.id,
        )
        .join(RecommendationOutcome, RecommendationOutcome.impression_id == RecommendationImpression.id)
        .join(Track, Track.id == RecommendationImpression.track_id)
        .where(RecommendationOutcome.outcome_status == OutcomeStatus.TRAINING_READY.value)
        .order_by(RecommendationRequest.requested_at, RecommendationImpression.position)
        # A request's context is large and the join repeats it per impression; load it once each.
        .options(defer(RecommendationRequest.context))
    )
    if settings.training.excluded_users:
        stmt = stmt.where(
            RecommendationRequest.user_id.not_in(
                select(User.id).where(User.jellyfin_user_id.in_(settings.training.excluded_users))
            )
        )

    examples: list[TrainingExample] = []
    penalty = settings.recommendation.recent_exposure_penalty
    for request, impression, outcome, track in session.execute(stmt):
        features = logged_features(request, impression.track_id)
        vector = outcome_from_row(outcome, exposure_level=impression.exposure_level)
        if features is None or not was_seen(vector):
            continue
        examples.append(
            TrainingExample(
                example_id=uuid.uuid4(),
                request_id=request.id,
                impression_id=impression.id,
                user_id=request.user_id,
                track_id=impression.track_id,
                server_id=request.server_id,
                session_id=request.session_id,
                surface=request.recommendation_type,
                requested_at=request.requested_at,
                features=features,
                outcome=vector,
                utility=utility_label(vector),
                play_target=play_label(vector),
                skip_target=skip_label(vector),
                preference_target=preference_label(vector),
                baseline_score=baseline_score(
                    features,
                    recent_exposure_penalty=penalty,
                    weights=settings.recommendation.baseline_weights,
                ),
                position=int(impression.position),
                exposure_level=int(impression.exposure_level),
                candidate=candidate_from_impression(impression),
                jellyfin_track_id=track.jellyfin_id,
                seed_type=request.seed_type,
                seed_id=request.seed_id,
            )
        )
    examples.sort(key=lambda item: (item.requested_at, item.request_id.hex, item.position))
    return examples


def write_dataset(examples: Iterable[TrainingExample], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_record(), default=str))
            handle.write("\n")
            count += 1
    return count
