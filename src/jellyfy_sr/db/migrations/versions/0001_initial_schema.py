"""Initial Jellyfy SR schema.

Revision ID: 0001_initial_schema
Revises:
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SCHEMAS = ("library", "behavior", "features", "models", "sync")

_STATEMENTS = (
    """
    CREATE TABLE library.servers (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        jellyfin_server_id TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_sync_at TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE library.users (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        jellyfin_user_id TEXT NOT NULL,
        name TEXT NOT NULL DEFAULT '',
        available BOOLEAN NOT NULL DEFAULT true,
        retired_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_seen_at TIMESTAMPTZ,
        CONSTRAINT users_server_jellyfin_id_key UNIQUE (server_id, jellyfin_user_id)
    )
    """,
    """
    CREATE TABLE library.artists (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        jellyfin_id TEXT NOT NULL,
        name TEXT NOT NULL,
        genres TEXT[] NOT NULL DEFAULT '{}',
        tags TEXT[] NOT NULL DEFAULT '{}',
        metadata JSONB NOT NULL DEFAULT '{}',
        available BOOLEAN NOT NULL DEFAULT true,
        retired_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT artists_server_jellyfin_id_key UNIQUE (server_id, jellyfin_id)
    )
    """,
    """
    CREATE TABLE library.albums (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        jellyfin_id TEXT NOT NULL,
        artist_id UUID REFERENCES library.artists(id) ON DELETE SET NULL,
        name TEXT NOT NULL,
        year INTEGER,
        genres TEXT[] NOT NULL DEFAULT '{}',
        tags TEXT[] NOT NULL DEFAULT '{}',
        metadata JSONB NOT NULL DEFAULT '{}',
        available BOOLEAN NOT NULL DEFAULT true,
        retired_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT albums_server_jellyfin_id_key UNIQUE (server_id, jellyfin_id)
    )
    """,
    """
    CREATE TABLE library.tracks (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        jellyfin_id TEXT NOT NULL,
        artist_id UUID REFERENCES library.artists(id) ON DELETE SET NULL,
        album_id UUID REFERENCES library.albums(id) ON DELETE SET NULL,
        title TEXT NOT NULL,
        duration_ms INTEGER,
        track_number INTEGER,
        disc_number INTEGER,
        year INTEGER,
        genres TEXT[] NOT NULL DEFAULT '{}',
        tags TEXT[] NOT NULL DEFAULT '{}',
        media_path TEXT,
        media_hash TEXT,
        metadata JSONB NOT NULL DEFAULT '{}',
        available BOOLEAN NOT NULL DEFAULT true,
        retired_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT tracks_server_jellyfin_id_key UNIQUE (server_id, jellyfin_id)
    )
    """,
    "CREATE INDEX tracks_artist_idx ON library.tracks(artist_id)",
    "CREATE INDEX tracks_album_idx ON library.tracks(album_id)",
    "CREATE INDEX tracks_server_idx ON library.tracks(server_id)",
    "CREATE INDEX tracks_media_hash_idx ON library.tracks(server_id, media_hash) WHERE media_hash IS NOT NULL",
    """
    CREATE TABLE behavior.user_track_state (
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
        track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE CASCADE,
        is_favorite BOOLEAN NOT NULL DEFAULT false,
        play_count INTEGER NOT NULL DEFAULT 0,
        last_played_at TIMESTAMPTZ,
        total_play_ms BIGINT NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, track_id)
    )
    """,
    """
    CREATE TABLE behavior.user_artist_state (
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
        artist_id UUID NOT NULL REFERENCES library.artists(id) ON DELETE CASCADE,
        is_favorite BOOLEAN NOT NULL DEFAULT false,
        play_count INTEGER NOT NULL DEFAULT 0,
        last_played_at TIMESTAMPTZ,
        total_play_ms BIGINT NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, artist_id)
    )
    """,
    """
    CREATE TABLE behavior.sessions (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
        client_session_id TEXT,
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_activity_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        context JSONB NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX sessions_user_idx ON behavior.sessions(user_id, started_at DESC)",
    """
    CREATE TYPE behavior.listening_event_type AS ENUM (
        'PLAY_START', 'PLAY_COMPLETE', 'SKIP', 'PAUSE', 'RESUME', 'REPLAY', 'FAVORITE', 'UNFAVORITE'
    )
    """,
    """
    CREATE TABLE behavior.listening_events (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE RESTRICT,
        track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE RESTRICT,
        artist_id UUID REFERENCES library.artists(id) ON DELETE SET NULL,
        album_id UUID REFERENCES library.albums(id) ON DELETE SET NULL,
        session_id UUID REFERENCES behavior.sessions(id) ON DELETE SET NULL,
        event_type behavior.listening_event_type NOT NULL,
        position_ms INTEGER,
        duration_ms INTEGER,
        occurred_at TIMESTAMPTZ NOT NULL,
        source TEXT NOT NULL,
        source_event_id TEXT NOT NULL,
        recommendation_request_id UUID,
        metadata JSONB NOT NULL DEFAULT '{}',
        CONSTRAINT listening_events_source_event_key UNIQUE (source, source_event_id)
    )
    """,
    "CREATE INDEX listening_events_user_time_idx ON behavior.listening_events(user_id, occurred_at DESC)",
    "CREATE INDEX listening_events_track_time_idx ON behavior.listening_events(track_id, occurred_at DESC)",
    "CREATE INDEX listening_events_session_idx ON behavior.listening_events(session_id)",
    "CREATE INDEX listening_events_recommendation_idx ON behavior.listening_events(recommendation_request_id)",
    """
    CREATE TABLE behavior.recommendation_requests (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE RESTRICT,
        session_id UUID REFERENCES behavior.sessions(id) ON DELETE SET NULL,
        candidate_pool_recorded_at TIMESTAMPTZ,
        recommendation_type TEXT NOT NULL,
        seed_type TEXT,
        seed_id UUID,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        feature_schema_version INTEGER NOT NULL,
        candidate_schema_version INTEGER NOT NULL,
        requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        context JSONB NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE behavior.recommendation_candidates (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        recommendation_request_id UUID NOT NULL
            REFERENCES behavior.recommendation_requests(id) ON DELETE CASCADE,
        track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE CASCADE,
        candidate_sources JSONB NOT NULL DEFAULT '[]',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT recommendation_candidates_request_track_key UNIQUE (recommendation_request_id, track_id)
    )
    """,
    "CREATE INDEX recommendation_candidates_created_at_idx ON behavior.recommendation_candidates(created_at)",
    "CREATE INDEX recommendation_candidates_track_idx ON behavior.recommendation_candidates(track_id)",
    """
    CREATE TABLE behavior.recommendation_impressions (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        recommendation_request_id UUID NOT NULL
            REFERENCES behavior.recommendation_requests(id) ON DELETE CASCADE,
        track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE RESTRICT,
        position INTEGER NOT NULL,
        score DOUBLE PRECISION NOT NULL,
        reason JSONB NOT NULL DEFAULT '{}',
        candidate_sources JSONB NOT NULL DEFAULT '[]',
        candidate_scores JSONB NOT NULL DEFAULT '{}',
        model_version TEXT NOT NULL,
        exposure_level SMALLINT NOT NULL DEFAULT 0,
        shown_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX recommendation_impressions_request_idx "
    "ON behavior.recommendation_impressions(recommendation_request_id)",
    "CREATE INDEX recommendation_impressions_track_idx ON behavior.recommendation_impressions(track_id)",
    """
    CREATE TABLE behavior.recommendation_outcomes (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        impression_id UUID NOT NULL
            REFERENCES behavior.recommendation_impressions(id) ON DELETE CASCADE,
        played BOOLEAN NOT NULL DEFAULT false,
        play_seconds DOUBLE PRECISION NOT NULL DEFAULT 0,
        completion_ratio DOUBLE PRECISION NOT NULL DEFAULT 0,
        skipped BOOLEAN NOT NULL DEFAULT false,
        skip_ratio DOUBLE PRECISION,
        completed BOOLEAN NOT NULL DEFAULT false,
        favorited BOOLEAN NOT NULL DEFAULT false,
        replayed_same_session BOOLEAN NOT NULL DEFAULT false,
        replayed_later BOOLEAN NOT NULL DEFAULT false,
        outcome_status TEXT NOT NULL DEFAULT 'OBSERVING',
        first_observed_at TIMESTAMPTZ,
        matured_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT recommendation_outcomes_impression_id_key UNIQUE (impression_id),
        CONSTRAINT recommendation_outcomes_status_check
            CHECK (outcome_status IN ('OBSERVING', 'MATURE', 'TRAINING_READY'))
    )
    """,
    """
    CREATE TABLE features.runtime_settings (
        key TEXT PRIMARY KEY,
        value JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE features.track_embeddings (
        track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        dimensions INTEGER NOT NULL,
        embedding vector NOT NULL,
        source_hash TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (track_id, kind)
    )
    """,
    """
    CREATE TABLE features.user_embeddings (
        user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        dimensions INTEGER NOT NULL,
        embedding vector NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (user_id, kind)
    )
    """,
    """
    CREATE TABLE models.model_versions (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        name TEXT NOT NULL,
        version TEXT NOT NULL,
        model_type TEXT NOT NULL,
        status TEXT NOT NULL,
        artifact_path TEXT,
        metrics JSONB NOT NULL DEFAULT '{}',
        hyperparameters JSONB NOT NULL DEFAULT '{}',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        activated_at TIMESTAMPTZ,
        CONSTRAINT model_versions_name_version_key UNIQUE (name, version),
        CONSTRAINT model_versions_status_check
            CHECK (status IN ('TRAINING', 'EVALUATED', 'ACTIVE', 'REJECTED', 'RETIRED'))
    )
    """,
    "CREATE UNIQUE INDEX model_versions_single_active_idx ON models.model_versions(name) WHERE status = 'ACTIVE'",
    """
    CREATE TABLE models.training_runs (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        model_version_id UUID NOT NULL REFERENCES models.model_versions(id),
        started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        completed_at TIMESTAMPTZ,
        status TEXT NOT NULL,
        training_examples BIGINT,
        metrics JSONB NOT NULL DEFAULT '{}',
        parameters JSONB NOT NULL DEFAULT '{}',
        error TEXT
    )
    """,
    """
    CREATE TABLE sync.sync_state (
        server_id UUID PRIMARY KEY REFERENCES library.servers(id) ON DELETE CASCADE,
        last_library_sync_at TIMESTAMPTZ,
        last_user_sync_at TIMESTAMPTZ,
        last_playback_sync_at TIMESTAMPTZ,
        library_sync_cursor TEXT,
        user_sync_cursor TEXT,
        playback_sync_cursor TEXT,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    for schema in _SCHEMAS:
        op.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    for statement in _STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    for schema in reversed(_SCHEMAS):
        op.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
