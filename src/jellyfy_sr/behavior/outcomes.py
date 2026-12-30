"""Recompute recommendation outcomes from the immutable event stream."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import DateTime, and_, cast, exists, func, or_, select
from sqlalchemy.orm import Session, aliased, load_only

from jellyfy_sr.config import Settings
from jellyfy_sr.db.behavior import BehaviorRepository
from jellyfy_sr.db.models import (
    ListeningEvent,
    ListeningSession,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
)
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.feedback import ListeningEventType, OutcomeStatus

COMPLETION_RATIO = 0.90
BATCH_SIZE = 500
# Covers an event whose transaction commits after a run has already read past it.
INGEST_MARGIN = timedelta(minutes=15)


@dataclass(frozen=True)
class OutcomeSnapshot:
    played: bool
    play_seconds: float
    completion_ratio: float
    skipped: bool
    skip_ratio: float | None
    completed: bool
    favorited: bool
    replayed_same_session: bool
    replayed_later: bool
    first_observed_at: datetime | None
    status: OutcomeStatus
    matured_at: datetime | None


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _metadata(event: object) -> dict:
    raw = getattr(event, "extra_metadata", None)
    if not isinstance(raw, dict):
        raw = getattr(event, "metadata", None)
    return raw if isinstance(raw, dict) else {}


def _attributes_explicitly(event: object) -> bool:
    """The client names the request on every recommended play, so no name means another origin.

    Older clients dropped the name after 30 minutes and still need the session rule.
    """
    context = _metadata(event).get("context")
    return isinstance(context, dict) and context.get("attribution") == "explicit"


def _counts_for_request(
    event: object,
    request: RecommendationRequest,
    session_row: ListeningSession | None,
    inactivity_minutes: int,
) -> bool:
    """A listen counts when it names this request, or, for older clients, falls inside this session.

    Jellyfin user-data rows are resume points with no listen duration. They update
    play counts and must not label a recommendation.
    """
    if _metadata(event).get("origin") == "jellyfin-user-data":
        return False
    at = _aware(event.occurred_at)
    if at < _aware(request.requested_at):
        return False
    linked = getattr(event, "recommendation_request_id", None)
    if linked == request.id:
        return True
    if linked is not None or session_row is None or _attributes_explicitly(event):
        return False
    if getattr(event, "session_id", None) not in {None, session_row.id}:
        return False
    session_end = _aware(session_row.last_activity_at) + timedelta(minutes=inactivity_minutes)
    return at <= session_end


# A process restart mints a new client session and can omit the request id.
# These events still belong to the listen that is already open for this impression.
_CONTINUATION_TYPES = {
    ListeningEventType.PAUSE,
    ListeningEventType.RESUME,
    ListeningEventType.PLAY_COMPLETE,
    ListeningEventType.SKIP,
    ListeningEventType.FAVORITE,
    ListeningEventType.UNFAVORITE,
}
_TERMINAL_TYPES = {ListeningEventType.SKIP, ListeningEventType.PLAY_COMPLETE}


def _continues_open_listen(
    event: object,
    request: RecommendationRequest,
    open_events: list,
    inactivity_minutes: int,
) -> bool:
    """Count an unlinked follow-up while the recommendation's listen is still open.

    A later play of the same track, or anything after skip/complete, does not count.
    PLAY_START stays out: a new visit must name the request or share the session.
    """
    if _metadata(event).get("origin") == "jellyfin-user-data":
        return False
    if not open_events:
        return False
    linked = getattr(event, "recommendation_request_id", None)
    if linked not in {None, request.id}:
        return False
    if getattr(event, "event_type", None) not in _CONTINUATION_TYPES:
        return False
    at = _aware(event.occurred_at)
    if at < _aware(request.requested_at):
        return False
    prior = [item for item in open_events if _aware(item.occurred_at) <= at]
    if not prior:
        return False
    if any(item.event_type in _TERMINAL_TYPES and _aware(item.occurred_at) < at for item in prior):
        return False
    last_at = max(_aware(item.occurred_at) for item in prior)
    return at - last_at <= timedelta(minutes=max(1, inactivity_minutes))


def _relevant_events(
    events: list,
    request: RecommendationRequest,
    session_row: ListeningSession | None,
    inactivity_minutes: int,
) -> list:
    relevant: list = []
    for event in sorted(events, key=lambda item: _aware(item.occurred_at)):
        if _counts_for_request(event, request, session_row, inactivity_minutes) or _continues_open_listen(
            event, request, relevant, inactivity_minutes
        ):
            relevant.append(event)
    return relevant


def derive_outcome(
    *,
    request: RecommendationRequest,
    impression: RecommendationImpression,
    events: list[ListeningEvent],
    session_row: ListeningSession | None,
    now: datetime,
    inactivity_minutes: int,
    later_replay_days: int,
    favorite_window_days: int,
    training_ready_hours: int,
) -> OutcomeSnapshot:
    now = _aware(now)
    shown_at = _aware(impression.shown_at)
    relevant = _relevant_events(events, request, session_row, inactivity_minutes)
    played = False
    skipped = False
    skip_ratio: float | None = None
    completed = False
    favorited = False
    max_position = 0
    duration = 0
    play_starts = 0
    replay_same = False
    replay_later = False
    first_at: datetime | None = None

    session_end = None
    if session_row is not None:
        session_end = _aware(session_row.last_activity_at) + timedelta(minutes=inactivity_minutes)

    for event in relevant:
        at = _aware(event.occurred_at)
        first_at = at if first_at is None else min(first_at, at)
        if event.position_ms is not None:
            max_position = max(max_position, event.position_ms)
        if event.duration_ms:
            duration = max(duration, event.duration_ms)
        if event.event_type in {
            ListeningEventType.PLAY_START,
            ListeningEventType.PLAY_COMPLETE,
            ListeningEventType.SKIP,
            ListeningEventType.REPLAY,
        }:
            played = True
        if event.event_type is ListeningEventType.PLAY_START:
            play_starts += 1
        if event.event_type is ListeningEventType.PLAY_COMPLETE:
            completed = True
        if event.event_type is ListeningEventType.SKIP:
            skipped = True
            if event.position_ms is not None and (event.duration_ms or duration):
                denom = event.duration_ms or duration
                if denom:
                    skip_ratio = event.position_ms / denom
        if event.event_type is ListeningEventType.FAVORITE:
            favorited = True
        if event.event_type is ListeningEventType.UNFAVORITE:
            favorited = False
        if event.event_type is ListeningEventType.REPLAY:
            if session_row is not None and event.session_id == session_row.id:
                replay_same = True
            elif session_end is not None and at > session_end:
                replay_later = True
            elif session_row is None or event.session_id != request.session_id:
                replay_later = True

    if play_starts >= 2:
        replay_same = True

    completion_ratio = 1.0 if completed else 0.0
    if duration and max_position:
        completion_ratio = max(completion_ratio, min(max_position / duration, 1.0))
    if completion_ratio >= COMPLETION_RATIO:
        completed = True
    play_seconds = max_position / 1000.0 if max_position else (duration / 1000.0 if completed else 0.0)

    first_observed = first_at or shown_at
    session_closed = now >= shown_at + timedelta(minutes=inactivity_minutes)
    if session_end is not None:
        session_closed = session_closed or now >= session_end

    terminal = skipped or completed or played
    mature = False
    if terminal and (replay_same or replay_later or session_closed):
        mature = True
    elif session_closed:
        mature = True

    favorite_deadline = shown_at + timedelta(days=favorite_window_days)
    later_deadline = shown_at + timedelta(days=later_replay_days)
    ready_after = shown_at + timedelta(hours=training_ready_hours)
    status = OutcomeStatus.OBSERVING
    matured_at = None
    if mature:
        status = OutcomeStatus.MATURE
        matured_at = now
        if now >= ready_after or favorited or replay_later or now >= later_deadline or now >= favorite_deadline:
            status = OutcomeStatus.TRAINING_READY

    return OutcomeSnapshot(
        played=played,
        play_seconds=play_seconds,
        completion_ratio=completion_ratio,
        skipped=skipped,
        skip_ratio=skip_ratio,
        completed=completed,
        favorited=favorited,
        replayed_same_session=replay_same,
        replayed_later=replay_later,
        first_observed_at=first_observed if relevant else None,
        status=status,
        matured_at=matured_at,
    )


def apply_snapshot(outcome: RecommendationOutcome, snapshot: OutcomeSnapshot, now: datetime) -> None:
    outcome.played = snapshot.played
    outcome.play_seconds = snapshot.play_seconds
    outcome.completion_ratio = snapshot.completion_ratio
    outcome.skipped = snapshot.skipped
    outcome.skip_ratio = snapshot.skip_ratio
    outcome.completed = snapshot.completed
    outcome.favorited = snapshot.favorited
    outcome.replayed_same_session = snapshot.replayed_same_session
    outcome.replayed_later = snapshot.replayed_later
    outcome.first_observed_at = snapshot.first_observed_at
    outcome.outcome_status = snapshot.status.value
    if snapshot.status is not OutcomeStatus.OBSERVING:
        outcome.matured_at = snapshot.matured_at or outcome.matured_at or now
    outcome.updated_at = now


def _ingested_at(event):
    # Events the server writes itself carry no receivedAt; their occurred_at is the write time.
    received = event.extra_metadata["receivedAt"].astext
    return func.coalesce(cast(received, DateTime(timezone=True)), event.occurred_at)


def _can_change():
    """Outcomes whose inputs may differ since they were last computed.

    No outcome is ever closed for good: a client can report a listen for an old
    request at any time. So besides the ones still waiting on the clock, look for
    events and session activity newer than the outcome itself.
    """
    cutoff = RecommendationOutcome.updated_at - INGEST_MARGIN
    listen = aliased(ListeningEvent)
    neighbour = aliased(ListeningEvent)
    of_impression = and_(
        listen.user_id == RecommendationRequest.user_id,
        listen.track_id == RecommendationImpression.track_id,
        listen.occurred_at >= RecommendationRequest.requested_at,
    )
    # A longer session can take in events that used to fall after its end.
    session_moved = or_(
        exists().where(
            ListeningSession.id == RecommendationRequest.session_id,
            ListeningSession.last_activity_at > cutoff,
        ),
        exists().where(
            neighbour.session_id == RecommendationRequest.session_id,
            _ingested_at(neighbour) > cutoff,
        ),
    )
    return or_(
        RecommendationOutcome.outcome_status != OutcomeStatus.TRAINING_READY.value,
        exists().where(of_impression, _ingested_at(listen) > cutoff),
        and_(exists().where(of_impression), session_moved),
    )


def recompute_outcomes(
    session: Session,
    settings: Settings,
    *,
    now: datetime | None = None,
    full: bool = False,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Recompute in committed batches. Use ``full`` after changing the outcome rules or settings."""
    clock = _aware(now or utcnow())
    behavior = BehaviorRepository(session)
    # Only the columns the rules read: a request's context is large and would repeat per row.
    query = (
        select(RecommendationOutcome, RecommendationImpression, RecommendationRequest)
        .join(
            RecommendationImpression,
            RecommendationOutcome.impression_id == RecommendationImpression.id,
        )
        .join(
            RecommendationRequest,
            RecommendationImpression.recommendation_request_id == RecommendationRequest.id,
        )
        .options(
            load_only(
                RecommendationImpression.recommendation_request_id,
                RecommendationImpression.track_id,
                RecommendationImpression.shown_at,
            ),
            load_only(
                RecommendationRequest.user_id,
                RecommendationRequest.session_id,
                RecommendationRequest.requested_at,
            ),
        )
        .order_by(RecommendationOutcome.id)
        .limit(batch_size)
    )
    if not full:
        query = query.where(_can_change())
    updated = 0
    last_id = None
    while True:
        rows = session.execute(
            query if last_id is None else query.where(RecommendationOutcome.id > last_id)
        ).all()
        if not rows:
            return updated
        last_id = rows[-1][0].id
        for outcome, impression, request in rows:
            events = behavior.events_for_user_track(
                request.user_id, impression.track_id, since=request.requested_at
            )
            session_row = session.get(ListeningSession, request.session_id) if request.session_id else None
            snapshot = derive_outcome(
                request=request,
                impression=impression,
                events=events,
                session_row=session_row,
                now=clock,
                inactivity_minutes=settings.session.inactivity_minutes,
                later_replay_days=settings.outcomes.later_replay_days,
                favorite_window_days=settings.outcomes.favorite_window_days,
                training_ready_hours=settings.outcomes.training_ready_hours,
            )
            apply_snapshot(outcome, snapshot, clock)
        updated += len(rows)
        session.commit()
