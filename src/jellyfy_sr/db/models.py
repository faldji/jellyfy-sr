"""SQLAlchemy models for the corrected Jellyfy SR schema (§§5–7)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from jellyfy_sr.domain.feedback import ListeningEventType


class Base(DeclarativeBase):
    pass


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )


class Server(Base):
    __tablename__ = "servers"
    __table_args__ = {"schema": "library"}

    id: Mapped[uuid.UUID] = _uuid_pk()
    jellyfin_server_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    users: Mapped[list[User]] = relationship(back_populates="server")


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("server_id", "jellyfin_user_id", name="users_server_jellyfin_id_key"),
        {"schema": "library"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    jellyfin_user_id: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    available: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    server: Mapped[Server] = relationship(back_populates="users")


class Artist(Base):
    __tablename__ = "artists"
    __table_args__ = (
        UniqueConstraint("server_id", "jellyfin_id", name="artists_server_jellyfin_id_key"),
        {"schema": "library"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    jellyfin_id: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    genres: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    tags: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    available: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Album(Base):
    __tablename__ = "albums"
    __table_args__ = (
        UniqueConstraint("server_id", "jellyfin_id", name="albums_server_jellyfin_id_key"),
        {"schema": "library"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    jellyfin_id: Mapped[str] = mapped_column(Text, nullable=False)
    artist_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.artists.id", ondelete="SET NULL"),
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int | None] = mapped_column(Integer)
    genres: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    tags: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    available: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Track(Base):
    __tablename__ = "tracks"
    __table_args__ = (
        UniqueConstraint("server_id", "jellyfin_id", name="tracks_server_jellyfin_id_key"),
        Index("tracks_artist_idx", "artist_id"),
        Index("tracks_album_idx", "album_id"),
        Index("tracks_server_idx", "server_id"),
        Index(
            "tracks_media_hash_idx",
            "server_id",
            "media_hash",
            postgresql_where=text("media_hash IS NOT NULL"),
        ),
        {"schema": "library"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    jellyfin_id: Mapped[str] = mapped_column(Text, nullable=False)
    artist_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.artists.id", ondelete="SET NULL"),
    )
    album_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.albums.id", ondelete="SET NULL"),
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    track_number: Mapped[int | None] = mapped_column(Integer)
    disc_number: Mapped[int | None] = mapped_column(Integer)
    year: Mapped[int | None] = mapped_column(Integer)
    genres: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    tags: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    media_path: Mapped[str | None] = mapped_column(Text)
    media_hash: Mapped[str | None] = mapped_column(Text)
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    available: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class UserTrackState(Base):
    __tablename__ = "user_track_state"
    __table_args__ = {"schema": "behavior"}

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    track_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.tracks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    is_favorite: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    play_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    last_played_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    total_play_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))


class UserArtistState(Base):
    __tablename__ = "user_artist_state"
    __table_args__ = {"schema": "behavior"}

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    artist_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.artists.id", ondelete="CASCADE"),
        primary_key=True,
    )
    is_favorite: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    play_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    last_played_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    total_play_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))


class ListeningSession(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        Index("sessions_user_idx", "user_id", text("started_at DESC")),
        {"schema": "behavior"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    client_session_id: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_activity_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    context: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class ListeningEvent(Base):
    __tablename__ = "listening_events"
    __table_args__ = (
        UniqueConstraint("source", "source_event_id", name="listening_events_source_event_key"),
        Index("listening_events_user_time_idx", "user_id", text("occurred_at DESC")),
        Index("listening_events_track_time_idx", "track_id", text("occurred_at DESC")),
        Index("listening_events_session_idx", "session_id"),
        Index("listening_events_recommendation_idx", "recommendation_request_id"),
        {"schema": "behavior"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    track_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.tracks.id", ondelete="RESTRICT"),
        nullable=False,
    )
    artist_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.artists.id", ondelete="SET NULL"),
    )
    album_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.albums.id", ondelete="SET NULL"),
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("behavior.sessions.id", ondelete="SET NULL"),
    )
    event_type: Mapped[ListeningEventType] = mapped_column(
        Enum(
            ListeningEventType,
            name="listening_event_type",
            schema="behavior",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        ),
        nullable=False,
    )
    position_ms: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    source_event_id: Mapped[str] = mapped_column(Text, nullable=False)
    recommendation_request_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class RecommendationRequest(Base):
    __tablename__ = "recommendation_requests"
    __table_args__ = {"schema": "behavior"}

    id: Mapped[uuid.UUID] = _uuid_pk()
    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("behavior.sessions.id", ondelete="SET NULL"),
    )
    candidate_pool_recorded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    recommendation_type: Mapped[str] = mapped_column(Text, nullable=False)
    seed_type: Mapped[str | None] = mapped_column(Text)
    seed_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    feature_schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    context: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class RecommendationCandidate(Base):
    __tablename__ = "recommendation_candidates"
    __table_args__ = (
        UniqueConstraint(
            "recommendation_request_id",
            "track_id",
            name="recommendation_candidates_request_track_key",
        ),
        Index("recommendation_candidates_created_at_idx", "created_at"),
        Index("recommendation_candidates_track_idx", "track_id"),
        {"schema": "behavior"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    recommendation_request_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("behavior.recommendation_requests.id", ondelete="CASCADE"),
        nullable=False,
    )
    track_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.tracks.id", ondelete="CASCADE"),
        nullable=False,
    )
    candidate_sources: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RecommendationImpression(Base):
    __tablename__ = "recommendation_impressions"
    __table_args__ = (
        Index("recommendation_impressions_request_idx", "recommendation_request_id"),
        Index("recommendation_impressions_track_idx", "track_id"),
        {"schema": "behavior"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    recommendation_request_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("behavior.recommendation_requests.id", ondelete="CASCADE"),
        nullable=False,
    )
    track_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.tracks.id", ondelete="RESTRICT"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    reason: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    candidate_sources: Mapped[list[Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    candidate_scores: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    exposure_level: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default=text("0"))
    shown_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RecommendationOutcome(Base):
    __tablename__ = "recommendation_outcomes"
    __table_args__ = (
        UniqueConstraint("impression_id", name="recommendation_outcomes_impression_id_key"),
        CheckConstraint(
            "outcome_status IN ('OBSERVING', 'MATURE', 'TRAINING_READY')",
            name="recommendation_outcomes_status_check",
        ),
        {"schema": "behavior"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    impression_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("behavior.recommendation_impressions.id", ondelete="CASCADE"),
        nullable=False,
    )
    played: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    play_seconds: Mapped[float] = mapped_column(Float, nullable=False, server_default=text("0"))
    completion_ratio: Mapped[float] = mapped_column(Float, nullable=False, server_default=text("0"))
    skipped: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    skip_ratio: Mapped[float | None] = mapped_column(Float)
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    favorited: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    replayed_same_session: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    replayed_later: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    outcome_status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'OBSERVING'")
    )
    first_observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    matured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RuntimeSetting(Base):
    __tablename__ = "runtime_settings"
    __table_args__ = {"schema": "features"}

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class TrackEmbedding(Base):
    __tablename__ = "track_embeddings"
    __table_args__ = {"schema": "features"}

    track_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.tracks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    kind: Mapped[str] = mapped_column(Text, primary_key=True)
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(), nullable=False)
    source_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class UserEmbedding(Base):
    __tablename__ = "user_embeddings"
    __table_args__ = {"schema": "features"}

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    kind: Mapped[str] = mapped_column(Text, primary_key=True)
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("name", "version", name="model_versions_name_version_key"),
        CheckConstraint(
            "status IN ('TRAINING', 'EVALUATED', 'ACTIVE', 'REJECTED', 'RETIRED')",
            name="model_versions_status_check",
        ),
        Index(
            "model_versions_single_active_idx",
            "name",
            unique=True,
            postgresql_where=text("status = 'ACTIVE'"),
        ),
        {"schema": "models"},
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    model_type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class TrainingRun(Base):
    __tablename__ = "training_runs"
    __table_args__ = {"schema": "models"}

    id: Mapped[uuid.UUID] = _uuid_pk()
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("models.model_versions.id"),
        nullable=False,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    training_examples: Mapped[int | None] = mapped_column(BigInteger)
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    parameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    error: Mapped[str | None] = mapped_column(Text)


class SyncState(Base):
    __tablename__ = "sync_state"
    __table_args__ = {"schema": "sync"}

    server_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("library.servers.id", ondelete="CASCADE"),
        primary_key=True,
    )
    last_library_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_user_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_playback_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    library_sync_cursor: Mapped[str | None] = mapped_column(Text)
    user_sync_cursor: Mapped[str | None] = mapped_column(Text)
    playback_sync_cursor: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
