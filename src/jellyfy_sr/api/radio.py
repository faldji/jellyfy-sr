"""Radio and similar-item routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.api.recommendations import RecommendationResponse, _run
from jellyfy_sr.domain.recommendation import RecommendationType

router = APIRouter(prefix="/api/v1")


@router.get("/radio/tracks/{track_id}", response_model=RecommendationResponse)
def track_radio(
    track_id: str,
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    currentTrackId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.TRACK_RADIO,
        limit=limit, session_id=sessionId, current_track_id=currentTrackId or track_id,
        seed_track_id=track_id,
    )


@router.get("/radio/artists/{artist_id}", response_model=RecommendationResponse)
def artist_radio(
    artist_id: str,
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    currentTrackId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.ARTIST_RADIO,
        limit=limit, session_id=sessionId, current_track_id=currentTrackId,
        seed_artist_id=artist_id,
    )


@router.get("/radio/albums/{album_id}", response_model=RecommendationResponse)
def album_radio(
    album_id: str,
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    currentTrackId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.ALBUM_RADIO,
        limit=limit, session_id=sessionId, current_track_id=currentTrackId,
        seed_album_id=album_id,
    )


@router.get("/tracks/{track_id}/similar", response_model=RecommendationResponse)
def similar_tracks(
    track_id: str,
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.SIMILAR_TRACK,
        limit=limit, session_id=sessionId, seed_track_id=track_id, current_track_id=track_id,
    )


@router.get("/artists/{artist_id}/similar", response_model=RecommendationResponse)
def similar_artists(
    artist_id: str,
    limit: int | None = Query(default=None, ge=1, le=100),
    sessionId: str | None = None,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> RecommendationResponse:
    return _run(
        session, caller, RecommendationType.SIMILAR_ARTIST,
        limit=limit, session_id=sessionId, seed_artist_id=artist_id,
    )
