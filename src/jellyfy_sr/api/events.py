"""POST /api/v1/events — persist-and-ack mobile ingest."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from jellyfy_sr.api.auth import AuthenticatedUser, get_current_user
from jellyfy_sr.api.deps import get_db
from jellyfy_sr.behavior.ingest import EventIngestError, ingest_event
from jellyfy_sr.config import get_settings
from jellyfy_sr.domain.feedback import ListeningEventType

router = APIRouter(prefix="/api/v1")


class RecommendationRef(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requestId: uuid.UUID
    position: int | None = None


class EventEnvelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    eventId: str = Field(min_length=1)
    eventType: ListeningEventType
    occurredAt: datetime
    userId: str
    sessionId: str | None = None
    trackId: str
    source: str = "jellyfy-mobile"
    positionMs: int | None = None
    durationMs: int | None = None
    recommendation: RecommendationRef | None = None
    context: dict[str, Any] | None = None


class EventAck(BaseModel):
    accepted: bool
    duplicate: bool
    eventId: str


@router.post("/events", response_model=EventAck)
def post_event(
    envelope: EventEnvelope,
    session: Session = Depends(get_db),
    caller: AuthenticatedUser = Depends(get_current_user),
) -> EventAck:
    try:
        result = ingest_event(
            session,
            get_settings(),
            authenticated_user=caller.user,
            event_id=envelope.eventId,
            event_type=envelope.eventType,
            occurred_at=envelope.occurredAt,
            track_jellyfin_id=envelope.trackId,
            source=envelope.source,
            body_user_id=envelope.userId,
            client_session_id=envelope.sessionId,
            position_ms=envelope.positionMs,
            duration_ms=envelope.durationMs,
            request_id=envelope.recommendation.requestId if envelope.recommendation else None,
            impression_position=envelope.recommendation.position if envelope.recommendation else None,
            context=envelope.context,
        )
    except EventIngestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return EventAck(accepted=result.accepted, duplicate=result.duplicate, eventId=result.event_id)
