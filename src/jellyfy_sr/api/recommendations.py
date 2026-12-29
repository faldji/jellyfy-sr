"""Public recommendation routes under /api/v1."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from jellyfy_sr.api.admin import require_admin
from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.behavior.recommendations import mark_displayed
from jellyfy_sr.config import get_settings
from jellyfy_sr.db.models import RecommendationRequest
from jellyfy_sr.domain.recommendation import RecommendationType
from jellyfy_sr.recommend.service import RecommendService
from jellyfy_sr.runtime_settings import settings_for_session

router = APIRouter(prefix="/api/v1")


class Reason(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str


class RecommendationItem(BaseModel):
    trackId: str
    score: float
    reason: dict[str, Any]


class RecommendationResponse(BaseModel):
    requestId: uuid.UUID
    modelVersion: str
    recommendations: list[RecommendationItem]


class NextBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sessionId: str | None = None
    currentTrackId: str | None = None
    limit: int | None = Field(default=None, ge=1, le=100)


def _run(
    session: Session,
    caller: AuthenticatedUser,
    surface: RecommendationType,
    *,
    limit: int | None = None,
    query: str | None = None,
    session_id: str | None = None,
    current_track_id: str | None = None,
    seed_track_id: str | None = None,
    seed_artist_id: str | None = None,
    seed_album_id: str | None = None,
) -> RecommendationResponse:
    result = RecommendService(session, settings_for_session(session, get_settings())).recommend(
        caller.user,
        surface,
        limit=limit,
        query=query,
        client_session_id=session_id,
        current_track_jellyfin_id=current_track_id,
        seed_track_jellyfin_id=seed_track_id,
        seed_artist_jellyfin_id=seed_artist_id,
        seed_album_jellyfin_id=seed_album_id,
    )
    return RecommendationResponse(
        requestId=result.request_id,
        modelVersion=result.model_version,
        recommendations=[
            RecommendationItem(trackId=item.track_id, score=item.score, reason=item.reason)
            for item in result.recommendations
        ],
    )


@router.get("/recommendations", response_model=RecommendationResponse)
def home(
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    currentTrackId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.HOME,
        limit=limit, session_id=sessionId, current_track_id=currentTrackId,
    )


@router.get("/recommendations/search", response_model=RecommendationResponse)
def search(
    query: str = Query(min_length=1),
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    currentTrackId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.SEARCH,
        limit=limit, query=query, session_id=sessionId, current_track_id=currentTrackId,
    )


@router.post("/recommendations/next", response_model=RecommendationResponse)
def next_track(
    body: NextBody,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.NEXT,
        limit=body.limit,
        session_id=body.sessionId,
        current_track_id=body.currentTrackId,
        seed_track_id=body.currentTrackId,
    )


class DisplayedBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    positions: list[int] = Field(min_length=1, max_length=200)


@router.post("/recommendations/{request_id}/displayed")
def displayed(
    request_id: uuid.UUID,
    body: DisplayedBody,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> dict[str, int]:
    request = session.get(RecommendationRequest, request_id)
    if request is None or request.user_id != caller.user.id:
        raise HTTPException(status_code=404, detail="unknown requestId")
    return {"updated": mark_displayed(session, request, body.positions)}


@router.get("/debug/recommendations/{request_id}")
def debug_recommendation(
    request_id: uuid.UUID,
    session: Session = Depends(get_db),
    _: None = Depends(require_admin),
) -> dict[str, Any]:
    payload = RecommendService(
        session,
        settings_for_session(session, get_settings()),
    ).debug_payload(request_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="unknown requestId")
    return payload
