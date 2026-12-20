"""Persistence for user-state projections and immutable Jellyfin-sourced events."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from jellyfy_sr.db.models import (
    ListeningEvent,
    ListeningSession,
    RecommendationImpression,
    RecommendationOutcome,
    RecommendationRequest,
    UserArtistState,
    UserTrackState,
)
from jellyfy_sr.db.repositories import utcnow
from jellyfy_sr.domain.feedback import ListeningEventType


class BehaviorRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get_user_track_state(self, user_id: uuid.UUID, track_id: uuid.UUID) -> UserTrackState | None:
        return self.session.get(UserTrackState, (user_id, track_id))

    def get_user_artist_state(self, user_id: uuid.UUID, artist_id: uuid.UUID) -> UserArtistState | None:
        return self.session.get(UserArtistState, (user_id, artist_id))

    def upsert_user_track_state(
        self,
        user_id: uuid.UUID,
        track_id: uuid.UUID,
        *,
        is_favorite: bool | None = None,
        play_count: int | None = None,
        last_played_at: datetime | None = None,
        total_play_ms: int | None = None,
    ) -> UserTrackState:
        values: dict[str, Any] = {"user_id": user_id, "track_id": track_id}
        updates: dict[Any, Any] = {}
        if is_favorite is not None:
            values["is_favorite"] = is_favorite
            updates[UserTrackState.is_favorite] = is_favorite
        if play_count is not None:
            values["play_count"] = play_count
            updates[UserTrackState.play_count] = play_count
        if last_played_at is not None:
            values["last_played_at"] = last_played_at
            updates[UserTrackState.last_played_at] = last_played_at
        if total_play_ms is not None:
            values["total_play_ms"] = total_play_ms
            updates[UserTrackState.total_play_ms] = total_play_ms
        if not updates:
            existing = self.get_user_track_state(user_id, track_id)
            if existing is not None:
                return existing
        stmt = (
            insert(UserTrackState)
            .values(**values)
            .on_conflict_do_update(index_elements=[UserTrackState.user_id, UserTrackState.track_id], set_=updates)
            .returning(UserTrackState)
        )
        return self.session.scalars(stmt.execution_options(populate_existing=True)).one()

    def upsert_user_artist_state(
        self,
        user_id: uuid.UUID,
        artist_id: uuid.UUID,
        *,
        is_favorite: bool | None = None,
        play_count: int | None = None,
        last_played_at: datetime | None = None,
    ) -> UserArtistState:
        values: dict[str, Any] = {"user_id": user_id, "artist_id": artist_id}
        updates: dict[Any, Any] = {}
        if is_favorite is not None:
            values["is_favorite"] = is_favorite
            updates[UserArtistState.is_favorite] = is_favorite
        if play_count is not None:
            values["play_count"] = play_count
            updates[UserArtistState.play_count] = play_count
        if last_played_at is not None:
            values["last_played_at"] = last_played_at
            updates[UserArtistState.last_played_at] = last_played_at
        if not updates:
            existing = self.get_user_artist_state(user_id, artist_id)
            if existing is not None:
                return existing
        stmt = (
            insert(UserArtistState)
            .values(**values)
            .on_conflict_do_update(
                index_elements=[UserArtistState.user_id, UserArtistState.artist_id],
                set_=updates,
            )
            .returning(UserArtistState)
        )
        return self.session.scalars(stmt.execution_options(populate_existing=True)).one()

    def insert_listening_event(
        self,
        *,
        server_id: uuid.UUID,
        user_id: uuid.UUID,
        track_id: uuid.UUID,
        event_type: ListeningEventType,
        source: str,
        source_event_id: str,
        occurred_at: datetime | None = None,
        artist_id: uuid.UUID | None = None,
        album_id: uuid.UUID | None = None,
        session_id: uuid.UUID | None = None,
        recommendation_request_id: uuid.UUID | None = None,
        position_ms: int | None = None,
        duration_ms: int | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> ListeningEvent | None:
        stmt = (
            insert(ListeningEvent)
            .values(
                server_id=server_id,
                user_id=user_id,
                track_id=track_id,
                artist_id=artist_id,
                album_id=album_id,
                session_id=session_id,
                recommendation_request_id=recommendation_request_id,
                event_type=event_type,
                position_ms=position_ms,
                duration_ms=duration_ms,
                occurred_at=occurred_at or utcnow(),
                source=source,
                source_event_id=source_event_id,
                extra_metadata=extra_metadata or {},
            )
            .on_conflict_do_nothing(constraint="listening_events_source_event_key")
            .returning(ListeningEvent)
        )
        return self.session.scalars(stmt).one_or_none()

    def get_session_by_client_id(
        self, user_id: uuid.UUID, client_session_id: str
    ) -> ListeningSession | None:
        return self.session.scalar(
            select(ListeningSession)
            .where(
                ListeningSession.user_id == user_id,
                ListeningSession.client_session_id == client_session_id,
            )
            .order_by(ListeningSession.last_activity_at.desc())
        )

    def latest_session(self, user_id: uuid.UUID) -> ListeningSession | None:
        return self.session.scalar(
            select(ListeningSession)
            .where(ListeningSession.user_id == user_id)
            .order_by(ListeningSession.last_activity_at.desc())
        )

    def create_session(
        self,
        *,
        server_id: uuid.UUID,
        user_id: uuid.UUID,
        client_session_id: str | None,
        at: datetime,
        context: dict[str, Any] | None = None,
    ) -> ListeningSession:
        row = ListeningSession(
            server_id=server_id,
            user_id=user_id,
            client_session_id=client_session_id,
            started_at=at,
            last_activity_at=at,
            context=context or {},
        )
        self.session.add(row)
        self.session.flush()
        return row

    def events_for_user_track(
        self,
        user_id: uuid.UUID,
        track_id: uuid.UUID,
        *,
        since: datetime,
    ) -> list[ListeningEvent]:
        return list(
            self.session.scalars(
                select(ListeningEvent)
                .where(
                    ListeningEvent.user_id == user_id,
                    ListeningEvent.track_id == track_id,
                    ListeningEvent.occurred_at >= since,
                )
                .order_by(ListeningEvent.occurred_at.asc())
            )
        )

    def increment_play(
        self,
        user_id: uuid.UUID,
        track_id: uuid.UUID,
        *,
        occurred_at: datetime,
        play_ms: int = 0,
    ) -> UserTrackState:
        existing = self.get_user_track_state(user_id, track_id)
        play_count = (existing.play_count if existing else 0) + 1
        total = (existing.total_play_ms if existing else 0) + max(play_ms, 0)
        return self.upsert_user_track_state(
            user_id,
            track_id,
            play_count=play_count,
            last_played_at=occurred_at,
            total_play_ms=total,
        )

    def has_event(self, source: str, source_event_id: str) -> bool:
        return (
            self.session.scalar(
                select(ListeningEvent.id).where(
                    ListeningEvent.source == source,
                    ListeningEvent.source_event_id == source_event_id,
                )
            )
            is not None
        )
