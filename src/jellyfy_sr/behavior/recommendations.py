"""Persist recommendation requests, impressions, and observing outcomes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import (
    RecommendationCandidate,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
)
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.domain.recommendation import (
    BASELINE_MODEL_VERSION,
    CANDIDATE_SCHEMA_VERSION,
    DEFAULT_MODEL_NAME,
    FEATURE_SCHEMA_VERSION,
    RecommendationType,
)


@dataclass(frozen=True)
class ImpressionDraft:
    track_id: uuid.UUID
    position: int
    score: float
    reason: dict[str, Any] | None = None
    candidate_sources: list[str] | None = None
    candidate_scores: dict[str, Any] | None = None


@dataclass(frozen=True)
class CandidatePoolDraft:
    track_id: uuid.UUID
    candidate_sources: list[str]


def persist_recommendation(
    session: Session,
    *,
    server_id: uuid.UUID,
    user_id: uuid.UUID,
    recommendation_type: RecommendationType | str,
    impressions: list[ImpressionDraft],
    candidate_pool: list[CandidatePoolDraft] | None = None,
    session_id: uuid.UUID | None = None,
    seed_type: str | None = None,
    seed_id: uuid.UUID | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    model_version: str = BASELINE_MODEL_VERSION,
    feature_schema_version: int = FEATURE_SCHEMA_VERSION,
    candidate_schema_version: int = CANDIDATE_SCHEMA_VERSION,
    context: dict[str, Any] | None = None,
    requested_at: datetime | None = None,
) -> RecommendationRequest:
    requested_at = requested_at or utcnow()
    request = RecommendationRequest(
        server_id=server_id,
        user_id=user_id,
        session_id=session_id,
        candidate_pool_recorded_at=requested_at if candidate_pool is not None else None,
        recommendation_type=str(recommendation_type),
        seed_type=seed_type,
        seed_id=seed_id,
        model_name=model_name,
        model_version=model_version,
        feature_schema_version=feature_schema_version,
        candidate_schema_version=candidate_schema_version,
        requested_at=requested_at,
        context=context or {},
    )
    session.add(request)
    session.flush()
    if candidate_pool is not None:
        session.add_all(
            RecommendationCandidate(
                recommendation_request_id=request.id,
                track_id=candidate.track_id,
                candidate_sources=candidate.candidate_sources,
                created_at=request.requested_at,
            )
            for candidate in candidate_pool
        )
    shown_at = request.requested_at
    for draft in impressions:
        impression = RecommendationImpression(
            recommendation_request_id=request.id,
            track_id=draft.track_id,
            position=draft.position,
            score=draft.score,
            reason=draft.reason or {},
            candidate_sources=draft.candidate_sources or [],
            candidate_scores=draft.candidate_scores or {},
            model_version=model_version,
            exposure_level=0,
            shown_at=shown_at,
        )
        session.add(impression)
        session.flush()
        session.add(
            RecommendationOutcome(
                impression_id=impression.id,
                outcome_status=OutcomeStatus.OBSERVING.value,
                updated_at=utcnow(),
            )
        )
    session.flush()
    return request


def mark_displayed(
    session: Session, request: RecommendationRequest, positions: list[int]
) -> int:
    """Record which recommended positions the player actually put on screen."""
    updated = 0
    for impression in session.scalars(
        select(RecommendationImpression).where(
            RecommendationImpression.recommendation_request_id == request.id,
            RecommendationImpression.position.in_(positions),
        )
    ):
        if impression.exposure_level < 1:
            impression.exposure_level = 1
            updated += 1
    session.flush()
    return updated
