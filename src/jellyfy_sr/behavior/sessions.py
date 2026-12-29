"""Deterministic sessionization for ingest."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import ListeningSession, User
from jellyfy_sr.domain.feedback import ListeningEventType

MEANINGFUL_EVENTS = {
    ListeningEventType.PLAY_START,
    ListeningEventType.PLAY_COMPLETE,
    ListeningEventType.SKIP,
    ListeningEventType.PAUSE,
    ListeningEventType.RESUME,
    ListeningEventType.REPLAY,
}


def _session_for_time(
    repo: BehaviorRepository, user_id: uuid.UUID, occurred_at: datetime, threshold: timedelta,
) -> ListeningSession | None:
    latest = repo.latest_session(user_id, for_update=True)
    if latest is None:
        return None
    if latest.started_at <= occurred_at:
        return latest if occurred_at - latest.last_activity_at <= threshold else None
    return repo.session_at(user_id, occurred_at, threshold)


def resolve_session(
    repo: BehaviorRepository,
    user: User,
    *,
    client_session_id: str | None,
    occurred_at: datetime,
    event_type: ListeningEventType | None = None,
    inactivity_minutes: int,
    touch: bool = False,
) -> ListeningSession | None:
    """Attach activity to a listening session.

    `touch` refreshes the client session for a recommendation request without
    storing a listening event.
    """
    meaningful = touch or (event_type in MEANINGFUL_EVENTS if event_type is not None else False)
    if not meaningful and not client_session_id:
        latest = repo.latest_session(user.id)
        return latest

    if client_session_id:
        existing = repo.get_session_by_client_id(user.id, client_session_id, for_update=True)
        if existing is None:
            repo.lock_session_creation(user.id)
            existing = repo.get_session_by_client_id(user.id, client_session_id, for_update=True)
            if existing is None:
                return repo.create_session(
                    server_id=user.server_id,
                    user_id=user.id,
                    client_session_id=client_session_id,
                    at=occurred_at,
                )
        if meaningful:
            existing.last_activity_at = max(existing.last_activity_at, occurred_at)
        return existing

    threshold = timedelta(minutes=max(1, inactivity_minutes))
    latest = _session_for_time(repo, user.id, occurred_at, threshold)
    if latest is not None:
        latest.last_activity_at = max(latest.last_activity_at, occurred_at)
        return latest
    repo.lock_session_creation(user.id)
    latest = _session_for_time(repo, user.id, occurred_at, threshold)
    if latest is not None:
        latest.last_activity_at = max(latest.last_activity_at, occurred_at)
        return latest
    return repo.create_session(
        server_id=user.server_id,
        user_id=user.id,
        client_session_id=None,
        at=occurred_at,
    )
