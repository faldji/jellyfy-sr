"""Persist and expire recommendation candidate-pool telemetry."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import delete
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import RecommendationCandidate
from jellyfy_sr.db.repositories import utcnow

CANDIDATE_POOL_RETENTION = timedelta(days=30)


def purge_expired_candidate_pool(
    session: Session, *, now: datetime | None = None
) -> int:
    cutoff = (now or utcnow()) - CANDIDATE_POOL_RETENTION
    result = session.execute(
        delete(RecommendationCandidate).where(RecommendationCandidate.created_at < cutoff)
    )
    return max(0, result.rowcount or 0)
