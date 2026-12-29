from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

from jellyfy_sr.behavior.sessions import resolve_session
from jellyfy_sr.domain.feedback import ListeningEventType


class FakeSessions:
    def __init__(self) -> None:
        self.by_client: dict[str, object] = {}
        self.latest = None
        self.created: list[object] = []

    def lock_session_creation(self, user_id):
        pass

    def get_session_by_client_id(self, user_id, client_session_id, *, for_update=False):
        return self.by_client.get(client_session_id)

    def latest_session(self, user_id, *, for_update=False):
        return self.latest

    def session_at(self, user_id, occurred_at, threshold):
        matching = [
            row for row in self.created
            if row.started_at <= occurred_at <= row.last_activity_at + threshold
        ]
        return max(matching, key=lambda row: row.last_activity_at) if matching else None

    def create_session(self, **kwargs):
        row = SimpleNamespace(
            id=uuid4(),
            started_at=kwargs["at"],
            last_activity_at=kwargs["at"],
            client_session_id=kwargs.get("client_session_id"),
        )
        self.created.append(row)
        if row.client_session_id:
            self.by_client[row.client_session_id] = row
        self.latest = row
        return row


def test_client_session_id_reused() -> None:
    repo = FakeSessions()
    user = SimpleNamespace(id=uuid4(), server_id=uuid4())
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    first = resolve_session(
        repo, user, client_session_id="mobile-1", occurred_at=t0,
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    second = resolve_session(
        repo, user, client_session_id="mobile-1", occurred_at=t0 + timedelta(hours=5),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    assert first is second
    assert len(repo.created) == 1


def test_inactivity_opens_new_session() -> None:
    repo = FakeSessions()
    user = SimpleNamespace(id=uuid4(), server_id=uuid4())
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    first = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0,
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    same = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0 + timedelta(minutes=10),
        event_type=ListeningEventType.PAUSE, inactivity_minutes=30,
    )
    later = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0 + timedelta(minutes=41),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    assert first is same
    assert later is not first
    assert len(repo.created) == 2


def test_late_playback_uses_historical_session_or_creates_one() -> None:
    repo = FakeSessions()
    user = SimpleNamespace(id=uuid4(), server_id=uuid4())
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    historical = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0,
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    future = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0 + timedelta(hours=2),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    matched = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0 + timedelta(minutes=30),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    older = resolve_session(
        repo, user, client_session_id=None, occurred_at=t0 - timedelta(minutes=1),
        event_type=ListeningEventType.PLAY_START, inactivity_minutes=30,
    )
    assert matched is historical
    assert older not in (historical, future)
    assert future.last_activity_at == t0 + timedelta(hours=2)
