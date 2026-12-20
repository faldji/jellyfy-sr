"""Idempotent listening-event ingest and user-state projection."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from jellyfy_sr.behavior.sessions import resolve_session
from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import RecommendationRequest, Track, User
from jellyfy_sr.db.repositories import LibraryRepository, utcnow
from jellyfy_sr.domain.feedback import ListeningEventType


class EventIngestError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class IngestResult:
    accepted: bool
    duplicate: bool
    event_id: str


def _ensure_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def ingest_event(
    session: Session,
    settings: Settings,
    *,
    authenticated_user: User,
    event_id: str,
    event_type: ListeningEventType,
    occurred_at: datetime,
    track_jellyfin_id: str,
    source: str,
    body_user_id: str | None,
    client_session_id: str | None,
    position_ms: int | None,
    duration_ms: int | None,
    request_id: uuid.UUID | None,
    impression_position: int | None,
    context: dict[str, Any] | None,
) -> IngestResult:
    if body_user_id and body_user_id != authenticated_user.jellyfin_user_id:
        raise EventIngestError("userId does not match the authenticated user", status_code=403)
    if event_type is ListeningEventType.SKIP and position_ms is None:
        raise EventIngestError("positionMs is required for SKIP")

    library = LibraryRepository(session)
    behavior = BehaviorRepository(session)
    track = library.get_track_by_jellyfin_id(authenticated_user.server_id, track_jellyfin_id)
    if track is None or not track.available:
        raise EventIngestError("unknown trackId")

    occurred = _ensure_aware(occurred_at)
    listening_session = resolve_session(
        behavior,
        authenticated_user,
        client_session_id=client_session_id,
        occurred_at=occurred,
        event_type=event_type,
        inactivity_minutes=settings.session.inactivity_minutes,
    )

    recommendation_request_id = None
    if request_id is not None:
        request = session.get(RecommendationRequest, request_id)
        if request is not None and request.user_id == authenticated_user.id:
            recommendation_request_id = request.id
            _touch_impression(behavior, session, request, track, impression_position, event_type)

    received = utcnow()
    metadata: dict[str, Any] = {"receivedAt": received.isoformat()}
    if context:
        metadata["context"] = context

    inserted = behavior.insert_listening_event(
        server_id=authenticated_user.server_id,
        user_id=authenticated_user.id,
        track_id=track.id,
        event_type=event_type,
        source=source,
        source_event_id=event_id,
        occurred_at=occurred,
        artist_id=track.artist_id,
        album_id=track.album_id,
        session_id=listening_session.id if listening_session else None,
        recommendation_request_id=recommendation_request_id,
        position_ms=position_ms,
        duration_ms=duration_ms or track.duration_ms,
        extra_metadata=metadata,
    )
    if inserted is None:
        return IngestResult(accepted=True, duplicate=True, event_id=event_id)

    _apply_projection(behavior, authenticated_user, track, event_type, occurred, position_ms)
    return IngestResult(accepted=True, duplicate=False, event_id=event_id)


def _apply_projection(
    behavior: BehaviorRepository,
    user: User,
    track: Track,
    event_type: ListeningEventType,
    occurred_at: datetime,
    position_ms: int | None,
) -> None:
    if event_type is ListeningEventType.FAVORITE:
        behavior.upsert_user_track_state(user.id, track.id, is_favorite=True)
        if track.artist_id is not None:
            behavior.upsert_user_artist_state(user.id, track.artist_id, is_favorite=True)
        return
    if event_type is ListeningEventType.UNFAVORITE:
        behavior.upsert_user_track_state(user.id, track.id, is_favorite=False)
        return
    if event_type in {ListeningEventType.PLAY_START, ListeningEventType.REPLAY}:
        behavior.increment_play(user.id, track.id, occurred_at=occurred_at, play_ms=position_ms or 0)
        return
    if event_type in {ListeningEventType.PLAY_PROGRESS, ListeningEventType.PLAY_COMPLETE, ListeningEventType.SKIP}:
        existing = behavior.get_user_track_state(user.id, track.id)
        extra = position_ms or 0
        behavior.upsert_user_track_state(
            user.id,
            track.id,
            last_played_at=occurred_at,
            total_play_ms=(existing.total_play_ms if existing else 0) + extra,
        )


def _touch_impression(
    behavior: BehaviorRepository,
    session: Session,
    request: RecommendationRequest,
    track: Track,
    position: int | None,
    event_type: ListeningEventType,
) -> None:
    from sqlalchemy import select

    from jellyfy_sr.db.models import RecommendationImpression

    stmt = select(RecommendationImpression).where(
        RecommendationImpression.recommendation_request_id == request.id,
        RecommendationImpression.track_id == track.id,
    )
    if position is not None:
        stmt = stmt.where(RecommendationImpression.position == position)
    impression = session.scalar(stmt)
    if impression is None:
        return
    if event_type in {
        ListeningEventType.PLAY_START,
        ListeningEventType.PLAY_PROGRESS,
        ListeningEventType.PLAY_COMPLETE,
        ListeningEventType.SKIP,
        ListeningEventType.REPLAY,
    }:
        impression.exposure_level = max(impression.exposure_level, 3)
    else:
        impression.exposure_level = max(impression.exposure_level, 2)
