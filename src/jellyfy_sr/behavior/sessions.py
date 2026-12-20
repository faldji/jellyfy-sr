"""Deterministic sessionization for ingest."""

from __future__ import annotations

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
        existing = repo.get_session_by_client_id(user.id, client_session_id)
        if existing is not None:
            if meaningful:
                existing.last_activity_at = max(existing.last_activity_at, occurred_at)
            return existing
        return repo.create_session(
            server_id=user.server_id,
            user_id=user.id,
            client_session_id=client_session_id,
            at=occurred_at,
        )

    latest = repo.latest_session(user.id)
    threshold = timedelta(minutes=max(1, inactivity_minutes))
    if latest is not None and occurred_at - latest.last_activity_at <= threshold:
        if meaningful:
            latest.last_activity_at = max(latest.last_activity_at, occurred_at)
        return latest
    if not meaningful:
        return latest
    return repo.create_session(
        server_id=user.server_id,
        user_id=user.id,
        client_session_id=None,
        at=occurred_at,
    )
