from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

from jellyfy_sr.behavior.outcomes import derive_outcome
from jellyfy_sr.domain.feedback import ListeningEventType, OutcomeStatus


def _request(at: datetime, session_id=None):
    return SimpleNamespace(id=uuid4(), requested_at=at, session_id=session_id, user_id=uuid4())


def _impression(at: datetime):
    return SimpleNamespace(shown_at=at, track_id=uuid4())


def test_skip_marks_played_and_skipped() -> None:
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    request = _request(t0)
    event = SimpleNamespace(
        recommendation_request_id=request.id,
        occurred_at=t0 + timedelta(seconds=8),
        event_type=ListeningEventType.SKIP,
        position_ms=8000,
        duration_ms=180000,
        session_id=None,
    )
    snap = derive_outcome(
        request=request,
        impression=_impression(t0),
        events=[event],
        session_row=None,
        now=t0 + timedelta(hours=2),
        inactivity_minutes=30,
        later_replay_days=7,
        favorite_window_days=30,
        training_ready_hours=24,
    )
    assert snap.played is True
    assert snap.skipped is True
    assert snap.skip_ratio == 8000 / 180000
    assert snap.status is OutcomeStatus.MATURE


def test_complete_and_favorite_become_training_ready() -> None:
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    request = _request(t0)
    events = [
        SimpleNamespace(
            recommendation_request_id=request.id,
            occurred_at=t0 + timedelta(minutes=3),
            event_type=ListeningEventType.PLAY_COMPLETE,
            position_ms=237000,
            duration_ms=237000,
            session_id=None,
        ),
        SimpleNamespace(
            recommendation_request_id=request.id,
            occurred_at=t0 + timedelta(minutes=4),
            event_type=ListeningEventType.FAVORITE,
            position_ms=None,
            duration_ms=None,
            session_id=None,
        ),
    ]
    snap = derive_outcome(
        request=request,
        impression=_impression(t0),
        events=events,
        session_row=None,
        now=t0 + timedelta(hours=2),
        inactivity_minutes=30,
        later_replay_days=7,
        favorite_window_days=30,
        training_ready_hours=24,
    )
    assert snap.completed is True
    assert snap.favorited is True
    assert snap.completion_ratio == 1.0
    assert snap.status is OutcomeStatus.TRAINING_READY


def _play(at, *, request_id=None, session_id=None, position_ms=12000, origin=None):
    return SimpleNamespace(
        recommendation_request_id=request_id,
        occurred_at=at,
        event_type=ListeningEventType.PLAY_START,
        position_ms=position_ms,
        duration_ms=180000,
        session_id=session_id,
        extra_metadata={"origin": origin} if origin else {},
    )


def test_jellyfin_userdata_and_later_library_plays_do_not_label_the_impression() -> None:
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    session_id = uuid4()
    request = _request(t0, session_id=session_id)
    session_row = SimpleNamespace(
        id=session_id,
        started_at=t0,
        last_activity_at=t0 + timedelta(minutes=20),
    )
    events = [
        _play(t0 + timedelta(minutes=2), session_id=session_id, position_ms=0, origin="jellyfin-user-data"),
        _play(t0 + timedelta(hours=5), session_id=uuid4(), position_ms=90000),
    ]
    snap = derive_outcome(
        request=request,
        impression=_impression(t0),
        events=events,
        session_row=session_row,
        now=t0 + timedelta(hours=6),
        inactivity_minutes=30,
        later_replay_days=7,
        favorite_window_days=30,
        training_ready_hours=24,
    )
    assert snap.played is False
    assert snap.play_seconds == 0.0


def test_unlinked_play_inside_the_session_counts() -> None:
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    session_id = uuid4()
    request = _request(t0, session_id=session_id)
    session_row = SimpleNamespace(
        id=session_id,
        started_at=t0,
        last_activity_at=t0 + timedelta(minutes=20),
    )
    snap = derive_outcome(
        request=request,
        impression=_impression(t0),
        events=[_play(t0 + timedelta(minutes=4), session_id=session_id, position_ms=45000)],
        session_row=session_row,
        now=t0 + timedelta(hours=2),
        inactivity_minutes=30,
        later_replay_days=7,
        favorite_window_days=30,
        training_ready_hours=24,
    )
    assert snap.played is True
    assert snap.play_seconds == 45.0


def test_linked_play_counts_after_the_session_closes() -> None:
    t0 = datetime(2026, 8, 14, tzinfo=timezone.utc)
    request = _request(t0)
    snap = derive_outcome(
        request=request,
        impression=_impression(t0),
        events=[_play(t0 + timedelta(hours=3), request_id=request.id, position_ms=20000)],
        session_row=None,
        now=t0 + timedelta(hours=4),
        inactivity_minutes=30,
        later_replay_days=7,
        favorite_window_days=30,
        training_ready_hours=24,
    )
    assert snap.played is True
    assert snap.play_seconds == 20.0
