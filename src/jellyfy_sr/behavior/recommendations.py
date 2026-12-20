"""Persist recommendation requests, impressions, and observing outcomes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from jellyfy_sr.db.models import RecommendationImpression, RecommendationOutcome, RecommendationRequest
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.feedback import OutcomeStatus
from jellyfy_sr.domain.recommendation import BASELINE_MODEL_VERSION, DEFAULT_MODEL_NAME, RecommendationType


@dataclass(frozen=True)
class ImpressionDraft:
    track_id: uuid.UUID
    position: int
    score: float
    reason: dict[str, Any] | None = None
    candidate_sources: list[str] | None = None
    candidate_scores: dict[str, Any] | None = None


def persist_recommendation(
    session: Session,
    *,
    server_id: uuid.UUID,
    user_id: uuid.UUID,
    recommendation_type: RecommendationType | str,
    impressions: list[ImpressionDraft],
    session_id: uuid.UUID | None = None,
    seed_type: str | None = None,
    seed_id: uuid.UUID | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    model_version: str = BASELINE_MODEL_VERSION,
    feature_schema_version: int = 1,
    candidate_schema_version: int = 1,
    context: dict[str, Any] | None = None,
    requested_at: datetime | None = None,
) -> RecommendationRequest:
    request = RecommendationRequest(
        server_id=server_id,
        user_id=user_id,
        session_id=session_id,
        recommendation_type=str(recommendation_type),
        seed_type=seed_type,
        seed_id=seed_id,
        model_name=model_name,
        model_version=model_version,
        feature_schema_version=feature_schema_version,
        candidate_schema_version=candidate_schema_version,
        requested_at=requested_at or utcnow(),
        context=context or {},
    )
    session.add(request)
    session.flush()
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
