from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from jellyfy_sr.behavior.candidate_pool import purge_expired_candidate_pool
from jellyfy_sr.behavior.recommendations import CandidatePoolDraft, persist_recommendation
from jellyfy_sr.db.models import RecommendationCandidate, RecommendationRequest
from jellyfy_sr.db.repositories import LibraryRepository, utcnow
from jellyfy_sr.domain.recommendation import RecommendationType
from tests.conftest import require_database

pytestmark = pytest.mark.integration


def test_candidate_pool_retention_removes_ids_but_keeps_request() -> None:
    engine = create_engine(require_database(), pool_pre_ping=True)
    with Session(engine) as session:
        suffix = uuid4().hex[:8]
        library = LibraryRepository(session)
        server = library.upsert_server(f"pool-{suffix}", "Home")
        user = library.upsert_user(server.id, f"u-{suffix}")
        track = library.upsert_track(server.id, f"t-{suffix}", "Track")
        now = utcnow()
        old_request = persist_recommendation(
            session,
            server_id=server.id,
            user_id=user.id,
            recommendation_type=RecommendationType.HOME,
            impressions=[],
            candidate_pool=[CandidatePoolDraft(track.id, ["personal", "audio_similarity"])],
            requested_at=now - timedelta(days=31),
        )
        boundary_request = persist_recommendation(
            session,
            server_id=server.id,
            user_id=user.id,
            recommendation_type=RecommendationType.HOME,
            impressions=[],
            candidate_pool=[CandidatePoolDraft(track.id, ["personal"])],
            requested_at=now - timedelta(days=30),
        )
        recent_request = persist_recommendation(
            session,
            server_id=server.id,
            user_id=user.id,
            recommendation_type=RecommendationType.HOME,
            impressions=[],
            candidate_pool=[CandidatePoolDraft(track.id, ["personal"])],
            requested_at=now - timedelta(days=29),
        )
        empty_request = persist_recommendation(
            session,
            server_id=server.id,
            user_id=user.id,
            recommendation_type=RecommendationType.HOME,
            impressions=[],
            candidate_pool=[],
            requested_at=now,
        )
        session.flush()

        assert purge_expired_candidate_pool(session, now=now) == 1
        assert session.get(RecommendationRequest, old_request.id) is not None
        assert old_request.candidate_pool_recorded_at is not None
        assert session.scalar(
            select(RecommendationCandidate.id).where(
                RecommendationCandidate.recommendation_request_id == boundary_request.id
            )
        ) is not None
        assert session.scalar(
            select(RecommendationCandidate).where(
                RecommendationCandidate.recommendation_request_id == recent_request.id
            )
        ).candidate_sources == ["personal"]
        assert empty_request.candidate_pool_recorded_at is not None
        assert session.scalar(
            select(RecommendationCandidate.id).where(
                RecommendationCandidate.recommendation_request_id == empty_request.id
            )
        ) is None
        session.rollback()
    engine.dispose()
