# Jellyfy SR — Consolidated Implementation Specification

**Status:** Normative implementation specification  
**Supersedes:** all project `*.md` specification files in the source archive  
**Target:** Jellyfy SR v1, with an explicit deterministic v0.1 baseline and incremental ML rollout  
**Audience:** implementation agent / engineering team  
**Principle:** this document is self-contained; implementation decisions not stated as optional here are fixed by this specification.

Pre-implementation corrections in §58.14–§58.21 override any leftover example or diagram that still disagrees with those resolutions.

---

## 1. Scope and goals

Jellyfy SR is a recommendation-intelligence service for a Jellyfin installation.

The system must:

1. Treat Jellyfin as the authoritative source for library metadata, media identity, users, favorites, and playback history.
2. Maintain a local recommendation-oriented projection rather than duplicating the Jellyfin database.
3. Generate candidates using eight independent generators:
   - personal
   - collaborative
   - artist similarity
   - metadata/content similarity
   - audio similarity
   - user taste
   - session
   - exploration
4. Merge and deduplicate candidates while retaining generator provenance.
5. Build one deterministic, point-in-time-safe feature representation shared by inference and training.
6. Rank candidates with a deterministic baseline first, then a hybrid ML stack:
   - P(play)
   - P(skip)
   - P(strong preference)
   - LightGBM LambdaRank final ranker
7. Apply diversity and exploration as policy layers after relevance ranking.
8. Record recommendation requests, impressions, raw behavior, and derived outcomes so the system can learn from its own recommendations.
9. Support cold-start and graceful degradation when collaborative, session, or audio data is unavailable.
10. Support reproducible model versioning, evaluation, promotion, rollback, and point-in-time training.
11. Run locally beside Jellyfin using PostgreSQL + pgvector; no external vector database, Kafka, Celery, or distributed feature platform is required for the target scale.

Target scale for the initial implementation:

- ~10,000 tracks
- ~1,000 artists
- 5–10 users
- one Jellyfin server

The architecture must not depend on those exact values.

---

# 2. Normative architecture

## 2.1 Deployment

Deploy Jellyfy SR as a separate service on the same machine as Jellyfin.

```text
Mobile/Jellyfy client
        |
        | HTTPS / JSON
        v
+---------------------------+
| Jellyfy SR                |
|                           |
| FastAPI                   |
| Recommendation engine     |
| Feature engine            |
| Event ingestion           |
| Outcome processor          |
| Training worker            |
| Model registry             |
+-------------+-------------+
              |
              v
       PostgreSQL + pgvector
              |
              v
       local model artifacts

Jellyfy SR ---- Jellyfin API ----> Jellyfin
     |
     +---- local media paths ----> audio analysis
```

Responsibilities:

- **Jellyfin:** media/library source of truth.
- **Jellyfy SR:** recommendation intelligence, local projection, events, features, embeddings, candidate generation, ranking, training, model lifecycle.
- **Mobile client:** consumes recommendation APIs and sends client-observed events. It must never receive model internals, credentials, raw feature vectors, or training artifacts.

## 2.2 Technology stack

| Component | Required choice |
|---|---|
| Runtime | Python |
| API | FastAPI |
| Database | PostgreSQL |
| Vector search | pgvector |
| ML | LightGBM + scikit-learn |
| Data processing | Polars |
| Scheduler | APScheduler |
| Model artifacts | local filesystem |
| Audio processing | Python worker/job |
| API format | JSON/REST |
| Deployment | Docker Compose |
| ORM/database access | SQLAlchemy or equivalent PostgreSQL-safe layer |
| Migrations | Alembic |

Do not add distributed infrastructure unless implementation evidence shows the target scale requires it.

---

# 3. Repository structure

The implementation should follow this structure:

```text
jellyfy-sr/
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── README.md
├── alembic.ini
│
├── src/
│   └── jellyfy_sr/
│       ├── main.py
│       │
│       ├── api/
│       │   ├── recommendations.py
│       │   ├── events.py
│       │   ├── radio.py
│       │   └── health.py
│       │
│       ├── domain/
│       │   ├── candidate.py
│       │   ├── features.py
│       │   ├── recommendation.py
│       │   └── feedback.py
│       │
│       ├── candidates/
│       │   ├── personal.py
│       │   ├── collaborative.py
│       │   ├── artist.py
│       │   ├── metadata.py
│       │   ├── audio.py
│       │   ├── taste.py
│       │   ├── session.py
│       │   └── exploration.py
│       │
│       ├── features/
│       │   ├── builder.py
│       │   ├── user.py
│       │   ├── track.py
│       │   ├── interaction.py
│       │   ├── similarity.py
│       │   ├── session.py
│       │   └── discovery.py
│       │
│       ├── models/
│       │   ├── play.py
│       │   ├── skip.py
│       │   ├── preference.py
│       │   ├── ranker.py
│       │   ├── baseline.py
│       │   └── registry.py
│       │
│       ├── training/
│       │   ├── dataset.py
│       │   ├── labels.py
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   └── pipeline.py
│       │
│       ├── embeddings/
│       │   ├── audio.py
│       │   ├── metadata.py
│       │   └── similarity.py
│       │
│       ├── policy/
│       │   ├── diversity.py
│       │   ├── exploration.py
│       │   └── explanation.py
│       │
│       ├── jellyfin/
│       │   ├── client.py
│       │   ├── sync.py
│       │   └── models.py
│       │
│       ├── db/
│       │   ├── models.py
│       │   ├── repositories.py
│       │   └── migrations/
│       │
│       └── jobs/
│           ├── sync.py
│           ├── embeddings.py
│           ├── outcomes.py
│           └── training.py
│
└── tests/
```

The module boundaries are architectural, not cosmetic: candidate generators, feature construction, models, and policies must be replaceable independently.

---

# 4. Identity and tenancy

## 4.1 Canonical internal IDs

Every Jellyfin entity represented locally gets an internal UUID.

Never use a Jellyfin ID as the primary key or as a foreign key anywhere in the ML database.

Each local entity stores its Jellyfin ID as a unique external identifier scoped to a server.

**Public API and client event IDs are Jellyfin external IDs.** Path parameters such as `{trackId}`, `{artistId}`, and `{albumId}`, body fields such as `userId` and `trackId`, and returned `trackId` values are Jellyfin library IDs. Resolve them to local UUIDs at the service boundary. Never expose internal UUIDs on public recommendation or event APIs.

`requestId` is the UUID primary key of `behavior.recommendation_requests`. It is not a Jellyfin ID and not a prefixed string such as `req_123`.

This preserves learned history across Jellyfin metadata edits, rescans, media relocation, and migrations of an item that keeps the same Jellyfin ID.

If a Jellyfin ID itself changes:

1. The upsert key remains `(server_id, jellyfin_id)`.
2. The internal UUID never changes once assigned.
3. Remap onto an existing row only when a deterministic secondary key matches that row on the same server: for tracks, an identical media file hash; or an explicit remapping recorded by an operator/job.
4. Otherwise insert a new local entity.
5. Do not automatically merge two existing internal UUIDs in v1.

Internal UUIDs therefore survive metadata changes; they do not magically survive an undetectable Jellyfin ID replacement.

## 4.2 Server scoping

Everything is scoped to a `server_id`.

A model may be conceptually named `jellyfy-sr`, but behavioral data and learned recommendation state must not be shared across unrelated servers.

---

# 5. PostgreSQL schema

Create these PostgreSQL schemas:

```sql
CREATE SCHEMA IF NOT EXISTS library;
CREATE SCHEMA IF NOT EXISTS behavior;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS models;
CREATE SCHEMA IF NOT EXISTS sync;
```

Enable pgvector:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

## 5.1 Library tables

### `library.servers`

```sql
CREATE TABLE library.servers (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    jellyfin_server_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_sync_at TIMESTAMPTZ
);
```

### `library.users`

```sql
CREATE TABLE library.users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
    jellyfin_user_id TEXT NOT NULL,
    available BOOLEAN NOT NULL DEFAULT true,
    retired_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at TIMESTAMPTZ,
    UNIQUE(server_id, jellyfin_user_id)
);
```

Jellyfin is authoritative for user identity. Jellyfy SR must never invent a second user identity.

### `library.artists`

```sql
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
    UNIQUE(server_id, jellyfin_id)
);

CREATE INDEX artists_name_idx
ON library.artists USING gin (to_tsvector('simple', name));
```

Artist data supports multiple representations:

- metadata
- collaborative
- audio-derived
- user-affinity

These are not separate artist identities.

### `library.albums`

```sql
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
    UNIQUE(server_id, jellyfin_id)
);
```

### `library.tracks`

```sql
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
    UNIQUE(server_id, jellyfin_id)
);

CREATE INDEX tracks_artist_idx ON library.tracks(artist_id);
CREATE INDEX tracks_album_idx ON library.tracks(album_id);
CREATE INDEX tracks_server_idx ON library.tracks(server_id);
```

`media_path` is server-side only. Never return it to the mobile client.

---

# 6. Behavioral schema

## 6.1 User-track state

This is an aggregate/projection, not the immutable event log.

```sql
CREATE TABLE behavior.user_track_state (
    user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
    track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE CASCADE,
    is_favorite BOOLEAN NOT NULL DEFAULT false,
    play_count INTEGER NOT NULL DEFAULT 0,
    last_played_at TIMESTAMPTZ,
    total_play_ms BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY(user_id, track_id)
);
```

## 6.2 User-artist state

```sql
CREATE TABLE behavior.user_artist_state (
    user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
    artist_id UUID NOT NULL REFERENCES library.artists(id) ON DELETE CASCADE,
    is_favorite BOOLEAN NOT NULL DEFAULT false,
    play_count INTEGER NOT NULL DEFAULT 0,
    last_played_at TIMESTAMPTZ,
    total_play_ms BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY(user_id, artist_id)
);
```

## 6.3 Sessions

A session represents short-term listening context and must not overwrite long-term taste.

```sql
CREATE TABLE behavior.sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
    client_session_id TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_activity_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    context JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX sessions_user_idx
ON behavior.sessions(user_id, started_at DESC);
```

The implementation must use a deterministic sessionization policy. Default:

- a session starts on the first meaningful playback event;
- events separated by more than **30 minutes** of inactivity start a new session;
- an explicit client `sessionId` takes precedence when supplied;
- session state is updated on meaningful events.

The 30-minute threshold is configurable.

## 6.4 Immutable listening events

```sql
CREATE TYPE behavior.listening_event_type AS ENUM (
    'PLAY_START',
    'PLAY_PROGRESS',
    'PLAY_COMPLETE',
    'SKIP',
    'PAUSE',
    'RESUME',
    'REPLAY',
    'FAVORITE',
    'UNFAVORITE'
);
```

```sql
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
    UNIQUE(source, source_event_id)
);

CREATE INDEX listening_events_user_time_idx
ON behavior.listening_events(user_id, occurred_at DESC);

CREATE INDEX listening_events_track_time_idx
ON behavior.listening_events(track_id, occurred_at DESC);

CREATE INDEX listening_events_session_idx
ON behavior.listening_events(session_id);

CREATE INDEX listening_events_recommendation_idx
ON behavior.listening_events(recommendation_request_id);
```

Events are append-only. Never mutate historical events to reinterpret behavior.

`(source, source_event_id)` is the idempotency key. `source_event_id` is the client `eventId` for mobile events. If an upstream source does not supply an event id, the ingest layer MUST synthesize a deterministic id from the source payload so retries cannot insert a second row.

`user_id` and `track_id` use `ON DELETE RESTRICT` so a library deletion cannot erase immutable history. Library sync must tombstone, not hard-delete, those rows.

If interpretation changes, recompute derived outcomes from the immutable event stream.

## 6.5 Recommendation requests

Every recommendation operation creates one request record.

```sql
CREATE TABLE behavior.recommendation_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    server_id UUID NOT NULL REFERENCES library.servers(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE RESTRICT,
    session_id UUID REFERENCES behavior.sessions(id) ON DELETE SET NULL,
    recommendation_type TEXT NOT NULL,
    seed_type TEXT,
    seed_id UUID,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    feature_schema_version INTEGER NOT NULL,
    candidate_schema_version INTEGER NOT NULL,
    requested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    context JSONB NOT NULL DEFAULT '{}'
);
```

Canonical `recommendation_type` values:

- `HOME`
- `SEARCH`
- `NEXT`
- `TRACK_RADIO`
- `ARTIST_RADIO`
- `ALBUM_RADIO`
- `DISCOVER`
- `SIMILAR_TRACK`
- `SIMILAR_ARTIST`

`model_version` is the active bundle id (for example `2026-08-13-001` or `baseline-v0.1`). It is not a capability tag such as `v0.1` and not a semver string such as `1.0.0`.

`id` is the public `requestId`.

## 6.6 Recommendation impressions

An impression is a candidate that was returned by a recommendation request.

```sql
CREATE TABLE behavior.recommendation_impressions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    recommendation_request_id UUID NOT NULL
        REFERENCES behavior.recommendation_requests(id)
        ON DELETE CASCADE,
    track_id UUID NOT NULL
        REFERENCES library.tracks(id)
        ON DELETE RESTRICT,
    position INTEGER NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    reason JSONB NOT NULL DEFAULT '{}',
    candidate_sources JSONB NOT NULL DEFAULT '[]',
    candidate_scores JSONB NOT NULL DEFAULT '{}',
    model_version TEXT NOT NULL,
    exposure_level SMALLINT NOT NULL DEFAULT 0,
    shown_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX recommendation_impressions_request_idx
ON behavior.recommendation_impressions(recommendation_request_id);

CREATE INDEX recommendation_impressions_track_idx
ON behavior.recommendation_impressions(track_id);
```

`position` is zero-based.

`exposure_level`:

- `0`: generated/returned but not confirmed displayed
- `1`: displayed to user
- `2`: visibly selected/available in an exposed UI state
- `3`: played

A mobile client may confirm exposure using events. The server must not assume that every returned item was seen.

`shown_at` is the timestamp when the impression row was persisted (the candidate was returned). It is not confirmation that the user saw the item. Confirmed display is `exposure_level >= 1`. Do not treat `shown_at` as a display time unless the exposure level says the item was displayed.

## 6.7 Recommendation outcomes

This is the stable contract between raw events and training.

```sql
CREATE TABLE behavior.recommendation_outcomes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    impression_id UUID NOT NULL
        REFERENCES behavior.recommendation_impressions(id)
        ON DELETE CASCADE,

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

    UNIQUE(impression_id)
);
```

Outcome status — only these three values are stored:

- `OBSERVING`
- `MATURE`
- `TRAINING_READY`

There is no stored `NEW` status. An outcome row is created already `OBSERVING` when the impression is persisted.

Raw events remain authoritative; this table is recomputable.

## 6.8 Optional conceptual feedback view

Do not create a second mutable feedback source. If a feedback abstraction is useful in code, implement it as a derived domain object or SQL view over:

- recommendation impressions
- recommendation outcomes
- raw listening events

This resolves the earlier conceptual `RecommendationFeedback` entity without duplicating state.

---

# 7. ML storage

## 7.1 Track embeddings

```sql
CREATE TABLE features.track_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    track_id UUID NOT NULL REFERENCES library.tracks(id) ON DELETE CASCADE,
    embedding_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    embedding vector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(track_id, embedding_type, model_name, model_version)
);
```

Supported initial `embedding_type` values:

- `audio`
- `metadata`
- `semantic`
- `collaborative`

The actual vector dimension is model-specific and stored in `dimensions`.

## 7.2 Artist embeddings

```sql
CREATE TABLE features.artist_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    artist_id UUID NOT NULL REFERENCES library.artists(id) ON DELETE CASCADE,
    embedding_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    embedding vector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(artist_id, embedding_type, model_name, model_version)
);
```

## 7.3 User embeddings

```sql
CREATE TABLE features.user_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES library.users(id) ON DELETE CASCADE,
    embedding_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    embedding vector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(user_id, embedding_type, model_name, model_version)
);
```

Supported initial user embedding types:

- `long_term_taste`
- `recent_taste`
- `collaborative`

## 7.4 Model registry

```sql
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
    UNIQUE(name, version)
);
```

`version` is the bundle id (for example `2026-08-13-001` or `baseline-v0.1`). Capability tags `v0.1`–`v1.0` from §58.4 are rollout stages, not this column.

Statuses:

- `TRAINING`
- `EVALUATED`
- `ACTIVE`
- `REJECTED`
- `RETIRED`

## 7.5 Training runs

```sql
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
);
```

## 7.6 Synchronization state

```sql
CREATE TABLE sync.sync_state (
    server_id UUID PRIMARY KEY REFERENCES library.servers(id) ON DELETE CASCADE,
    last_library_sync_at TIMESTAMPTZ,
    last_user_sync_at TIMESTAMPTZ,
    last_playback_sync_at TIMESTAMPTZ,
    library_sync_cursor TEXT,
    user_sync_cursor TEXT,
    playback_sync_cursor TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

---

# 8. Jellyfin synchronization

## 8.1 Authority

Jellyfin is authoritative for:

- tracks
- artists
- albums
- media paths
- users
- favorites
- library metadata
- playback history available through Jellyfin

Jellyfy SR maintains a local projection for recommendation.

## 8.2 Sync modes

The implementation must support:

1. initial full synchronization;
2. periodic incremental synchronization;
3. resumable synchronization using `sync.sync_state`.

Initial schedule:

- library/user synchronization: every few minutes;
- playback synchronization: every few minutes;
- exact interval configurable.

## 8.3 Synchronization behavior

Upserts must be keyed by `(server_id, jellyfin_id)`.

Jellyfin deletions must not destroy recommendation history.

Required behavior:

1. When Jellyfin reports that a user, artist, album, or track is gone, tombstone the local row: set `available = false` and `retired_at = now()`. Do not `DELETE` the row.
2. Exclude unavailable library rows from current candidate generation and from public recommendations.
3. Keep `behavior.listening_events` and `behavior.recommendation_impressions` rows. Their library foreign keys use `ON DELETE RESTRICT` so a mistaken hard delete cannot cascade through history or outcomes.
4. If the same `(server_id, jellyfin_id)` reappears later, revive the existing row (`available = true`, `retired_at = NULL`). Do not allocate a new internal UUID.
5. Remap a changed Jellyfin ID onto an existing row only under the §4.1 secondary-key rules.

Hard-deleting a `library.servers` row is a full server wipe and may cascade. That is an operator action, not library sync.

## 8.4 Favorites

Favorites must update:

- `behavior.user_track_state.is_favorite`
- `behavior.user_artist_state.is_favorite` where applicable
- immutable `FAVORITE` / `UNFAVORITE` events when the source exposes the transition

Favorites are strong positive evidence but must not force recommendation.

---

# 9. Mobile event contract

`POST /api/v1/events` accepts **one JSON object** per request. A batch array is not supported in v1.

```json
{
  "eventId": "01J7Z8K3M2N4P5Q6R7S8T9V0XW",
  "eventType": "PLAY_START",
  "occurredAt": "2026-08-13T19:31:12.123Z",
  "userId": "a1b2c3d4e5f64789a0b1c2d3e4f50617",
  "sessionId": "mobile-session-id",
  "trackId": "f0e1d2c3b4a5968778695a4b3c2d1e0f",
  "source": "jellyfy-mobile",
  "positionMs": 0,
  "durationMs": 237000,
  "recommendation": {
    "requestId": "3f1c9a2e-8b4d-4f1a-9c2e-7a6b5d4c3e21",
    "position": 4
  },
  "context": {
    "queuePosition": 4
  }
}
```

`userId` and `trackId` are Jellyfin IDs. `requestId` is the UUID returned by a prior recommendation response. Example strings elsewhere in this document that look like `req_123` or `track-123` are non-normative.

### Required ingestion properties

- Persist `(source, eventId)` as `listening_events (source, source_event_id)`. That pair is the idempotency key.
- `eventId` must be unique per `source`. Retries with the same pair must not create a second row.
- `occurredAt` is the event timestamp; server receive time may also be stored in metadata.
- Resolve client library IDs to local canonical UUIDs before insert.
- `positionMs` and `durationMs` are optional top-level fields stored as `listening_events.position_ms` and `duration_ms`. They are required when `eventType` is `SKIP`, and should be sent for `PLAY_PROGRESS` and `PLAY_COMPLETE`. Do not bury skip timing only inside `context`.
- Authenticate the caller as specified in §10.5. The body `userId` is not authorization. If it is present and does not match the authenticated Jellyfin user, reject with `403`.

### Event types

`PLAY_START`, `PLAY_PROGRESS`, `PLAY_COMPLETE`, `SKIP`, `PAUSE`, `RESUME`, `REPLAY`, `FAVORITE`, `UNFAVORITE`.

### Playback progress

Do not send high-frequency progress events.

Use meaningful milestones or a final playback summary.

At minimum, `SKIP`, `PLAY_COMPLETE`, and explicit favorite/replay signals must be preserved.

A skip must include enough timing information to calculate:

```text
skip_ratio = position_ms / duration_ms
```

when duration is known.

### Ingest response

Ingest is persist-and-ack. No recommendation is computed on this path.

| Condition | Status | Body |
|---|---|---|
| New event stored | `200` | `{ "accepted": true, "duplicate": false, "eventId": "..." }` |
| Idempotent retry of the same `(source, eventId)` | `200` | `{ "accepted": true, "duplicate": true, "eventId": "..." }` |
| Invalid envelope or unknown event type | `400` | error object |
| Missing or invalid authentication | `401` | error object |
| Authenticated user does not match `userId`, or is not permitted | `403` | error object |

Phase 3 also ingests Jellyfin-sourced playback/favorite transitions. Those use the same `listening_events` table with `source` such as `jellyfin` and a deterministic `source_event_id`. They are not required to use this mobile JSON envelope.

---

# 10. Recommendation API

The API is versioned under `/api/v1`.

## 10.1 Endpoints

### General recommendations

```http
GET /api/v1/recommendations
```

### Search recommendations

```http
GET /api/v1/recommendations/search
```

### Next track

```http
POST /api/v1/recommendations/next
```

### Track radio

```http
GET /api/v1/radio/tracks/{trackId}
```

### Artist radio

```http
GET /api/v1/radio/artists/{artistId}
```

### Album radio

```http
GET /api/v1/radio/albums/{albumId}
```

### Similar artists

```http
GET /api/v1/artists/{artistId}/similar
```

### Similar tracks

```http
GET /api/v1/tracks/{trackId}/similar
```

### Discovery

```http
GET /api/v1/recommendations/discover
```

### Events

```http
POST /api/v1/events
```

### Debug

```http
GET /api/v1/debug/recommendations/{requestId}
```

### Health

```http
GET /health
```

## 10.2 Surface normalization

Internally every endpoint resolves to:

```python
RecommendationContext(
    user_id,
    surface,
    seed_track_id=None,
    seed_artist_id=None,
    seed_album_id=None,
    session_id=None,
    current_track_id=None,
    limit=20,
    query=None,
)
```

Canonical surfaces:

- `HOME`
- `SEARCH`
- `TRACK_RADIO`
- `ARTIST_RADIO`
- `ALBUM_RADIO`
- `NEXT`
- `DISCOVER`
- `SIMILAR_TRACK`
- `SIMILAR_ARTIST`

The model is shared; context changes candidate quotas, features, and policy.

HOME, SEARCH, DISCOVER, radio, and similar endpoints remain GET. Optional `session_id` and `current_track_id` on those surfaces are query parameters, not a reason to switch the method to POST. Only `NEXT` is POST, because it carries non-cacheable session and current-track context in the body.

GET query parameters (omit when unused):

| Parameter | Surfaces | Notes |
|---|---|---|
| `limit` | all GET recommendation routes | default `20` |
| `sessionId` | HOME, SEARCH, DISCOVER, radio, similar | optional |
| `currentTrackId` | HOME, SEARCH, DISCOVER, radio, similar | Jellyfin track id; optional |
| `query` | SEARCH | required for SEARCH |

`POST /api/v1/recommendations/next` body:

```json
{
  "sessionId": "mobile-session-id",
  "currentTrackId": "f0e1d2c3b4a5968778695a4b3c2d1e0f",
  "limit": 20
}
```

Path `{trackId}`, `{artistId}`, and `{albumId}` values are Jellyfin IDs.

v1 recommendation lists contain tracks only. HOME does not return artist, album, or playlist cards. The client hydrates `trackId` values through Jellyfin (`GET /Items?ids=…`) if it needs `BaseItem` fields.

Radio route mapping for a later client:

- seed `Audio` / `mediaType=Audio` → `GET /api/v1/radio/tracks/{trackId}`
- seed `MusicArtist` → `GET /api/v1/radio/artists/{artistId}`
- seed `MusicAlbum` → `GET /api/v1/radio/albums/{albumId}`

## 10.3 Recommendation response

```json
{
  "requestId": "3f1c9a2e-8b4d-4f1a-9c2e-7a6b5d4c3e21",
  "modelVersion": "2026-08-13-001",
  "recommendations": [
    {
      "trackId": "f0e1d2c3b4a5968778695a4b3c2d1e0f",
      "score": 0.934,
      "reason": {
        "type": "similar_taste",
        "artistSimilarity": 0.91,
        "sessionSimilarity": 0.87
      }
    }
  ]
}
```

`requestId` is `behavior.recommendation_requests.id`. `modelVersion` is the active bundle id from the deployed manifest (or `baseline-v0.1` when only the deterministic baseline is active). It is never a capability tag (`v0.1`…`v1.0`) and never a placeholder semver such as `1.0.0`. `trackId` is the Jellyfin track id.

`score` is a calibrated recommendation relevance score in `[0,1]`. It is **not** a probability of playback.

The public response must not expose:

- raw feature vectors
- model internals
- training labels
- model artifact paths
- media paths
- private candidate-generator details beyond safe explanation fields

## 10.4 Debug response

The debug endpoint may return:

```json
{
  "trackId": "f0e1d2c3b4a5968778695a4b3c2d1e0f",
  "finalScore": 0.934,
  "sources": [
    "artist_similarity",
    "audio_similarity",
    "taste"
  ],
  "features": {
    "artistSimilarity": 0.91,
    "audioSimilarity": 0.83,
    "tasteSimilarity": 0.89,
    "sessionSimilarity": 0.87
  },
  "model": {
    "version": "2026-08-13-001"
  }
}
```

Debug endpoints must be protected as administrative/internal endpoints.

## 10.5 Authentication

Public recommendation and event routes authenticate a Jellyfin user. The client sends the same MediaBrowser access token it already uses for Jellyfin:

```http
Authorization: MediaBrowser Client="Jellyfy", Device="…", DeviceId="…", Version="…", Token="<jellyfin-access-token>"
```

Jellyfy SR validates that token against Jellyfin (a short-lived validation cache is allowed). The authenticated Jellyfin user is bound to `library.users` via `(server_id, jellyfin_user_id)`.

Client authentication is not a substitute for that server-side binding. Do not trust a body or query `userId` to select another user.

Health (`GET /health`) is unauthenticated. Debug routes require separate administrative authorization; a normal user token is not sufficient.

---

# 11. Candidate generation

## 11.1 Principle

Candidate generation answers:

> Could this track be relevant?

Ranking answers:

> Given all available evidence, how strongly should this track be recommended?

Candidate generators must not perform final relevance ranking or diversity policy.

## 11.2 Eight generators

### C1 Personal

Sources:

- favorites
- recently played
- frequently played
- previously completed
- favorite artists
- favorite albums
- forgotten favorites
- unexplored tracks within favorite artists

Previously played tracks are not categorically excluded.

### C2 Collaborative

Implement three related graphs:

1. track ↔ track
2. artist ↔ artist
3. user ↔ user

Track CF:

```text
track A
  -> users who listened to A
  -> tracks those users also listened to
  -> candidate B
```

Artist-fan collaborative similarity uses users who favorite artists.

For artist association, use smoothed association strength rather than raw Jaccard alone. Candidate implementation may combine:

- co-favorite count
- weighted Jaccard
- confidence
- user affinity
- popularity correction
- smoothed lift/PMI/log-likelihood

For the initial small population, apply Bayesian/smoothing protection so 1–2 shared users cannot create an artificially strong association.

### C3 Artist similarity

Use:

- artist metadata
- genres
- tags
- description/semantic representation when available
- artist embeddings
- aggregated track representations

Flow:

```text
artist
 -> similar artists
 -> their tracks
 -> candidates
```

### C4 Metadata/content

Represent a track using:

- title
- artist
- album
- genres
- tags
- year
- styles
- artist/album/track descriptions when available

Use nearest-neighbor similarity to find semantically similar tracks.

This generator must remain separate from artist similarity.

### C5 Audio

Local media file:

```text
audio file
 -> audio embedding
 -> ANN search
 -> nearest tracks
```

Audio similarity should represent musical experience rather than duplicate detection.

Potential dimensions:

- timbre
- rhythm
- tempo
- instrumentation
- energy
- harmony
- vocal characteristics
- production characteristics
- danceability
- valence

Duplicate/remaster/version detection is a separate concern.

### C6 User taste

Maintain:

- long-term taste embedding
- recent taste embedding

Retrieve tracks nearest to the user's taste representation.

### C7 Session

Represent the current session separately from long-term taste.

Example:

```text
Radiohead -> Portishead -> Massive Attack -> Tricky
```

The session generator answers:

> What fits what the user is listening to right now?

Session influence is stronger for `NEXT` and radio than for `HOME`.

### C8 Exploration

Generate plausible, underexposed candidates.

Exploration must not mean random selection.

Initial retrieval heuristic:

```text
exploration_value =
    retrieval_quality
    * uncertainty
    * novelty
```

`retrieval_quality` is a cheap generator-local signal (for example metadata or artist similarity, or a popularity-adjusted prior). It is **not** the production `hybridScore`, LambdaRank score, or auxiliary-model P(play).

The exploration generator MUST NOT call FeatureBuilder, auxiliary models, LambdaRank, or the hybrid blend. Those run later for every surviving candidate, including exploration candidates. The generator only decides whether a track could be relevant as an underexposed option.

---

# 12. Candidate generator interface

```python
class CandidateGenerator(Protocol):
    name: str

    def generate(
        self,
        context: RecommendationContext,
        limit: int
    ) -> list[Candidate]:
        ...
```

```python
@dataclass
class Candidate:
    track_id: UUID
    source_scores: dict[str, float]
    source_ranks: dict[str, int]
    source_percentiles: dict[str, float]
    sources: set[str]
```

When multiple generators discover the same track, merge into one candidate.

Example:

```json
{
  "trackId": "X",
  "sources": [
    "audio_similarity",
    "artist_similarity",
    "collaborative"
  ],
  "generatorScores": {
    "audio_similarity": 0.91,
    "artist_similarity": 0.84,
    "collaborative": 0.78
  }
}
```

Retain provenance as ranker features.

---

# 13. Candidate quotas

Quotas are candidate-generation priorities, not model weights.

Default radio target: **800 raw candidates** before deduplication.

Example quota:

| Generator | Initial quota |
|---|---:|
| Artist | 200 |
| Collaborative | 150 |
| Audio | 150 |
| Metadata | 100 |
| Taste | 75 |
| Session | 75 |
| Personal | 25 |
| Exploration | 25 |
| **Total** | **800** |

After deduplication, fewer unique candidates are acceptable.

Context-specific priorities:

### HOME

Personal and taste are highest priority, followed by CF and artist/content similarity. Session and exploration are secondary.

### NEXT

Session is highest priority, then audio/CF/taste, with personal and exploration secondary.

### ARTIST_RADIO

Artist similarity is highest priority, then CF, audio, metadata, taste, session, exploration.

The exact quotas may be configured, but the implementation must preserve the conceptual distinction between quotas and ranker weights.

---

# 14. Candidate normalization

Generator scores are heterogeneous and must not be fed directly into a weighted formula.

Maintain for each generator:

- raw score
- rank
- percentile
- optional z-score
- optional calibrated score

Initial robust normalization:

```text
rank_percentile = 1 - ((rank - 1) / max(1, candidate_count - 1))
```

Thus rank 1 is 1.0 and the last candidate approaches 0.

Use generator-specific score calibration later if sufficient data exists.

---

# 15. Candidate filtering

Before feature construction/ranking, remove candidates that are impossible or invalid:

- currently playing track when the surface forbids immediate repetition
- unavailable media
- duplicate-version candidates when duplicate suppression identifies them
- tracks excluded by configured content policy
- invalid/deleted library records

Do **not** globally remove previously played tracks.

Do not impose artist/album repetition limits during candidate generation.

Diversity belongs to the final policy layer.

Recent skips are not an absolute exclusion by default; expose them as negative features and only use a short suppression window as a configurable safety policy when needed.

---

# 16. Feature store contract

The feature store is the central ML contract.

For every:

```text
(user, candidate_track, context, as_of)
```

produce a deterministic feature vector.

The same feature builder must be used for:

- inference
- training
- validation
- offline evaluation

Training supplies an `as_of` timestamp. Inference uses current time.

```python
class FeatureBuilder:
    def build(
        self,
        context: RecommendationContext,
        candidate: Candidate,
        as_of: datetime
    ) -> FeatureVector:
        ...
```

This is mandatory to prevent train/serve skew and temporal leakage.

---

# 17. Feature schema

## A. User

- `user.totalPlays`
- `user.uniqueTracks`
- `user.uniqueArtists`
- `user.uniqueAlbums`
- `user.favoriteTracks`
- `user.favoriteArtists`
- `user.activeDays`
- `user.accountAgeDays`
- `user.activityRate`
- `user.tasteStrength`

`tasteStrength ∈ [0,1]` represents confidence in personalization.

It should increase continuously with meaningful history rather than using only hard cold-start categories.

## B. Track

- `track.globalPlayCount`
- `track.uniqueUsers`
- `track.favoriteCount`
- `track.plays7d`
- `track.plays30d`
- `track.plays90d`
- `track.ageDays`
- `track.durationMs`
- `track.year`
- `track.artistPopularity`
- `track.albumPopularity`

Highly skewed counts should use `log1p`.

Popularity must be time-aware.

## C. User × Track

- `userTrack.playCount`
- `userTrack.totalPlayMs`
- `userTrack.completionRate`
- `userTrack.skipRate`
- `userTrack.favorite`
- `userTrack.lastPlayedAt`
- `userTrack.daysSinceLastPlay`
- `userTrack.recentPlayCount`

This distinguishes familiarity from preference.

## D. User × Artist

- `userArtist.playCount`
- `userArtist.uniqueTracksPlayed`
- `userArtist.totalPlayMs`
- `userArtist.completionRate`
- `userArtist.skipRate`
- `userArtist.favorite`
- `userArtist.lastPlayedAt`
- `userArtist.daysSinceLastPlay`
- `userArtist.affinity`

`artistAffinity` is a derived behavioral feature combining frequency, completion, explicit favorite, recency, and repetition. The learned ranker may later learn the exact weighting.

## E. Similarity

- `audioSimilarity`
- `audioTempoSimilarity`
- `audioEnergySimilarity`
- `audioDanceabilitySimilarity`
- `audioValenceSimilarity`
- `audioTimbreSimilarity`
- `audioInstrumentationSimilarity`
- `metadataSimilarity`
- `artistSimilarity`
- `albumSimilarity`
- `trackCFSimilarity`
- `artistCFSimilarity`
- `userCFSimilarity`
- `longTermTasteSimilarity`
- `recentTasteSimilarity`

Similarity values should generally be normalized to `[0,1]` or represented using rank/percentile.

## F. Session

- `sessionSimilarity`
- `previousTrackSimilarity`
- `artistContinuity`
- `genreContinuity`
- `energyContinuity`
- `sessionPosition`
- `sessionDuration`
- `tracksPlayedThisSession`
- `recentSessionSkipRate`
- `recentSessionCompletionRate`

Session representation must not overwrite long-term taste.

## G. Context

- `hourOfDay`
- `hourBucket`
- `dayOfWeek`
- `isWeekend`
- `recommendationType`
- `sessionLength`
- `queuePosition`

Context allows behavior such as time-of-day preference to emerge from data.

## H. Discovery

- `novelty`
- `userExposure`
- `artistExposure`
- `albumExposure`
- `daysSinceLastExposure`
- `uncertainty`
- `explorationValue`

Novelty is not random selection.

## I. Provenance

- `sourceCount`
- `fromPersonal`
- `fromCF`
- `fromArtist`
- `fromMetadata`
- `fromAudio`
- `fromTaste`
- `fromSession`
- `fromExploration`
- `bestGeneratorRank`
- `averageGeneratorPercentile`
- `generatorAgreement`

Agreement among independent candidate generators is a useful feature.

---

# 18. Feature availability

Missing data must not be represented solely as zero.

For every feature family that may be unavailable, expose an availability indicator.

Examples:

```text
audioSimilarity
audioSimilarityAvailable

trackCFSimilarity
trackCFAvailable

artistCFSimilarity
artistCFAvailable

sessionSimilarity
sessionAvailable
```

This is mandatory for learned features.

`0.0 + available=false` means "not available", not "genuinely dissimilar".

---

# 19. Point-in-time feature generation

This is non-negotiable.

For a training example at timestamp `T`, no information after `T` may influence:

- candidate features
- popularity
- user state
- embeddings derived from behavior
- exposure counts
- collaborative similarity
- taste representations
- session state

Example:

```text
Aug 1: recommendation occurs; user has not heard Track X
Aug 10: user plays Track X 30 times

Aug 1 training features must show no knowledge of the Aug 10 plays.
```

Do not store every feature snapshot forever.

Instead, dynamically reconstruct historical features as-of `T` from immutable events and versioned feature/embedding artifacts.

---

# 20. User taste representation

Maintain:

1. `long_term_taste`
2. `recent_taste`

Long-term representation should cover months of behavior.

Recent representation should use a bounded recent interaction window, initially approximately the last **20–100 meaningful interactions**, with the exact count configurable.

Do not let short-term behavior overwrite long-term taste.

---

# 21. Audio and metadata embeddings

## 21.1 Audio access

The installation must explicitly configure media paths, for example:

```yaml
media:
  paths:
    - /media/music
```

Jellyfy SR resolves a local track record to an accessible file.

If no file is accessible:

- audio embedding is unavailable;
- candidate generation skips audio;
- audio features are marked unavailable;
- metadata/artist/CF/taste/session generators continue.

## 21.2 Embedding lifecycle

For each track:

```text
new/changed track
 -> metadata embedding
 -> audio embedding
 -> vector storage
```

Avoid recomputation using:

- canonical track ID
- media file hash (`library.tracks.media_hash`)
- embedding model version

If the file hash and model version are unchanged, reuse the existing vector.

`media_hash` is also the v1 secondary key used to remap a track onto an existing internal UUID when its Jellyfin ID changes (§4.1).

---

# 22. Baseline recommender v0.1

Before ML, implement a deterministic baseline.

The source specifications contained inconsistent signs in the preliminary formula. The corrected baseline is additive for positive relevance features, with explicit penalties subtracted separately.

## 22.1 Base relevance

```text
baseScore =
    0.22 * tasteScore
  + 0.18 * sessionSimilarity
  + 0.15 * artistSimilarity
  + 0.15 * audioSimilarity
  + 0.10 * collaborativeScore
  + 0.05 * metadataSimilarity
  + 0.05 * familiarityScore
  + 0.05 * novelty
  + 0.05 * sourceAgreement
```

All inputs must be normalized to comparable ranges.

## 22.2 Penalties

```text
baselineScore =
    baseScore
  - 0.20 * recentSkipProbability
  - 0.10 * repetitionPenalty
  - recentExposurePenalty
```

`recentExposurePenalty` is configurable and should initially be small enough not to suppress genuine favorites.

The baseline is a benchmark and safety floor, not a claim of optimal weights.

---

# 23. Hybrid model architecture

The production ML architecture is:

```text
Candidate
   |
   v
Feature Builder
   |
   +-----------------------------+
   |                             |
   v                             v
P(play)                       P(skip)
   |                             |
   +-------------+---------------+
                 |
                 v
          P(strong preference)
                 |
                 v
          LambdaRank ranker
                 |
                 v
          learned rank score
                 |
                 v
     hybridScore blend (§24)
                 |
                 v
       diversity/exploration
                 |
                 v
            final list
```

## 23.1 Auxiliary models

Train:

1. **Play model** — predicts meaningful playback probability.
2. **Skip model** — predicts probability of early rejection.
3. **Preference model** — predicts strong preference.

Strong preference includes:

- high completion
- favorite
- replay

Do not create a separate model for every event type in v1.

## 23.2 Ranker

Use:

**LightGBM LambdaRank**

The ranker consumes:

- engineered features
- candidate provenance
- auxiliary model predictions

and learns relative ordering within recommendation requests.

Do not train a giant end-to-end neural recommender for the initial dataset size.

---

# 24. Hybrid score

The production system combines the learned ranker with the deterministic baseline.

```text
hybridScore =
    lambda * learnedRankScore
  + (1 - lambda) * baselineScore
```

Initial:

```text
lambda = 0.70
```

`lambda` is configuration, not hard-coded model logic.

As data quality improves, it may move toward 1.0.

Both components must be normalized to `[0,1]` before blending.

The “hybrid utility layer” in §23 is this `hybridScore`. It is not a second unpublished formula.

The public API `score` is a calibrated form of this relevance score, not a probability and not the training `utilityLabel`.

---

# 25. Auxiliary model targets

## 25.1 Play model

Positive:

- meaningful play after exposure.

Negative:

- exposed but not played, when exposure is sufficiently strong;
- strong early skip.

## 25.2 Skip model

Positive:

- early skip relative to track duration and user behavior.

Negative:

- meaningful playback.

## 25.3 Preference model

Positive:

- favorite
- later replay
- same-session replay
- very high completion

Negative:

- early skip
- repeated rejection

The full outcome vector is preserved even when one model target is derived from it.

---

# 26. Feedback and labeling

Never reduce behavior to simply liked/disliked.

Canonical outcome vector:

```json
{
  "played": true,
  "completionRatio": 0.87,
  "skipped": false,
  "favorited": false,
  "replayedSameSession": false,
  "replayedLater": true
}
```

## 26.1 Skip classification

Initial heuristic:

| Playback ratio | Interpretation |
|---:|---|
| 0–10% | strong negative |
| 10–25% | negative |
| 25–50% | weak negative / neutral |
| 50–75% | positive |
| 75–90% | strong positive |
| 90%+ | completion/very strong positive |

These are initial heuristics only.

Also use absolute playback seconds because duration changes the meaning of a percentage.

A 10-second play on a 30-second track is not equivalent to 10 seconds on a 12-minute track.

User-specific behavior should eventually influence interpretation using:

- median decision time
- median skip ratio
- average decision time

## 26.2 Favorite

A recommendation followed by a favorite is strong positive evidence.

Store it explicitly; do not collapse it immediately into a numeric label.

## 26.3 Replay

Replay is strong evidence.

Distinguish:

- same-session replay
- later replay

because they encode different intent.

## 26.4 Rediscovery

A recommendation can be excellent even if the track was previously known.

Do not treat "already played" as a negative label.

Track:

- familiarity
- exposure
- recency
- rediscovery

as separate concepts.

---

# 27. Outcome maturation

Outcome windows:

| Outcome | Initial observation window |
|---|---|
| Play / skip | immediate |
| Completion | track end |
| Same-session replay | session end |
| Later replay | 7–30 days |
| Favorite | up to 30 days |

These are defaults and configurable.

Outcome lifecycle (stored statuses only):

```text
OBSERVING          ← row created in this state
  |
  +--> playback
  +--> skip
  +--> favorite
  +--> replay
  |
  v
MATURE
  |
  v
TRAINING_READY
```

`NEW` is not a stored status and must not appear in `outcome_status`.

An outcome may be updated as later evidence arrives while it is `OBSERVING`. After `MATURE` / `TRAINING_READY`, later evidence may still be applied by recomputation; do not invent additional persisted statuses.

---

# 28. Negative classes

Do not treat non-play as automatically equivalent to dislike.

Use:

1. **Explicit negative**
   - strong skip, e.g. a few seconds into a long track.

2. **Weak negative**
   - exposed but not played.

3. **Exposure negative**
   - exposed repeatedly and consistently not played.

4. **Hard negative**
   - high predicted similarity/relevance but repeatedly rejected.

Hard negatives are especially valuable.

Example:

```text
high artist similarity
high audio similarity
high metadata similarity
+
repeated user skips
```

This teaches the model where superficial similarity fails.

---

# 29. Negative sampling

Do not rely primarily on random negatives.

Random negatives are too easy.

Prefer:

- candidates actually exposed in the same recommendation request;
- high-scoring candidates that were rejected;
- high audio/artist/metadata similarity candidates that were rejected;
- repeated exposure without engagement;
- candidates ranked highly by the baseline but rejected by the user.

Training groups should preserve the contextual competition that occurred in production.

---

# 30. Ranking label

Preserve the full outcome vector.

For ranking, derive a graded `utilityLabel`.

Initial utility should reward:

- meaningful play
- completion
- favorite
- replay

and penalize:

- early skip
- repeated rejection

The exact production rank score must **not** be the same as the training utility label.

The label is a target for learning relative ordering.

A practical initial label mapping is:

| Outcome class | Utility |
|---|---:|
| strong negative | 0.0 |
| negative | 0.15 |
| weak negative | 0.30 |
| neutral | 0.45 |
| play | 0.60 |
| strong positive | 0.75 |
| favorite | 0.90 |
| replay + strong positive | 1.00 |

The full behavior vector remains available to auxiliary models.

---

# 31. Ranking groups

The natural LambdaRank group is:

**one recommendation request**.

Example:

```text
Request 123
|
+-- Track A -> utility 1.00
+-- Track B -> utility 0.75
+-- Track C -> utility 0.45
+-- Track D -> utility 0.15
+-- Track E -> utility 0.00
```

Do not use one user as the ranking group.

This teaches contextual ordering.

---

# 32. Exposure and position bias

Every impression must preserve:

- request ID
- position
- exposure level
- shown timestamp
- final score
- model version
- candidate provenance

A positive action at position 0 is not equivalent to the same action at position 20.

For v1:

- include position as a feature;
- include exposure level;
- retain enough data for later inverse propensity weighting.

Counterfactual correction such as inverse propensity weighting is explicitly deferred from v1 but the event schema must preserve the required information.

---

# 33. Training data leakage prevention

The ranker must receive out-of-fold auxiliary predictions when auxiliary predictions are used as training features.

Do not train an auxiliary model on a row and then use its in-sample prediction on that same row as if it were an unseen inference prediction.

Training order:

1. build point-in-time base feature dataset;
2. train play model with time-based split;
3. train skip model;
4. train preference model;
5. generate out-of-fold auxiliary predictions for training rows;
6. append auxiliary predictions;
7. train LambdaRank;
8. evaluate the complete pipeline.

---

# 34. Training split

Use chronological splitting:

```text
oldest 70% -> train
next    15% -> validation
newest  15% -> test
```

Never randomly shuffle historical interactions across the temporal boundary.

The split must mimic production:

```text
past knowledge -> predict future behavior
```

Also report cold-start performance separately.

---

# 35. Cold-start regimes

## New user

Use primarily:

- metadata
- audio
- artist similarity
- global/recent popularity
- exploration

Collaborative and taste features are unavailable or weak.

## Emerging user

Blend:

- content
- audio
- personal
- collaborative
- early taste

## Established user

Use:

- personal
- collaborative
- long-term taste
- recent taste
- session
- content/audio

`tasteStrength` should control the transition continuously.

## Server cold start

With no historical events:

- collaborative unavailable;
- user embeddings weak/unavailable;
- audio + metadata + artist similarity must still produce useful recommendations.

---

# 36. Diversity and policy layer

Diversity is not part of the learned relevance score.

Correct pipeline:

```text
candidate generation
 -> relevance ranker
 -> diversity/policy
 -> final response
```

The policy layer may apply soft penalties for:

- same artist
- same album
- same track/version
- recent artist exposure
- excessive repetition

Example:

```text
finalScore =
    hybridScore
  - artistRepetitionPenalty
  - albumRepetitionPenalty
  - recentExposurePenalty
```

`relevanceScore` in the pipeline above is `hybridScore` from §24 (or the baseline score when no ML bundle is active).

Do not destroy relevance merely to enforce diversity.

MMR or learned diversity may be introduced later, but is not required for v1.

---

# 37. Exploration policy

Initial default:

```text
90% exploitation
10% exploration
```

This is configurable per surface.

Exploration candidates must first pass basic quality/relevance constraints.

Exploration is a post-ranking policy, not random noise added to the ranker.

---

# 38. Recommendation-surface behavior

## HOME

Prioritize:

1. personal
2. taste
3. CF
4. artist
5. audio
6. session
7. exploration

## NEXT

Prioritize:

1. session
2. audio
3. CF
4. taste
5. artist
6. personal
7. exploration

Session features and session generator receive substantially more influence.

## TRACK_RADIO

Prioritize:

1. track/audio similarity
2. CF
3. artist/content
4. taste
5. session
6. exploration

## ARTIST_RADIO

Prioritize:

1. artist similarity
2. artist/track CF
3. audio
4. metadata
5. taste
6. session
7. exploration

## ALBUM_RADIO

Use album context plus artist, track, audio, content, CF, taste, and session.

## SEARCH

Search relevance is primary; recommendation ranking may provide personalization among search-compatible tracks.

## DISCOVER

Increase novelty and exploration while retaining predicted relevance.

---

# 39. Explanation generation

Do not use an LLM to generate recommendation reasons.

Use deterministic evidence already available in the ranking pipeline.

Possible reason types:

- `similar_taste`
- `similar_artist`
- `similar_audio`
- `fits_session`
- `people_like_you`
- `rediscovery`
- `discover`

For each recommendation retain top contributing signals, for example:

```json
{
  "type": "similar_taste",
  "artistSimilarity": 0.91,
  "sessionSimilarity": 0.87,
  "audioSimilarity": 0.83
}
```

Explanations must be based on actual feature values and candidate provenance.

---

# 40. Recommendation request lifecycle

For every API request:

```text
1. Authenticate user
2. Resolve Jellyfin IDs -> local canonical IDs
3. Build RecommendationContext
4. Load active model bundle
5. Run surface-appropriate candidate generators
6. Merge/deduplicate candidates
7. Filter impossible candidates
8. Build current-time features
9. Run auxiliary models
10. Run LambdaRank
11. Blend learned score with deterministic baseline
12. Apply diversity policy
13. Apply exploration policy
14. Generate deterministic explanations
15. Persist recommendation_request
16. Persist recommendation_impressions
17. Return mobile-safe response
```

The request must not train a model.

---

# 41. Candidate/model versioning

Every recommendation request must record:

- model name
- model version (bundle id; see §7.4 and §42)
- feature schema version
- candidate schema version

These four values are first-class columns on `behavior.recommendation_requests`. Do not leave schema versions only inside `context` JSON.

Every impression must record the active model version (the same bundle id).

Capability tags `v0.1`–`v1.0` are rollout stages (§58.4). They are not stored as `model_version`.

This makes historical recommendation behavior reproducible.

---

# 42. Model artifacts

The active bundle is:

```text
models/
├── active/
│   ├── manifest.json
│   ├── play.joblib
│   ├── skip.joblib
│   ├── preference.joblib
│   ├── ranker.txt
│   └── preprocessing.joblib
│
├── versions/
│   ├── 2026-08-13-001/
│   ├── 2026-08-14-001/
│   └── ...
│
└── metadata/
```

Manifest example:

```json
{
  "modelVersion": "2026-08-13-001",
  "featureSchemaVersion": 1,
  "candidateSchemaVersion": 1,
  "modelSchemaVersion": 1,
  "ranker": "lightgbm_lambdarank",
  "createdAt": "2026-08-13T00:00:00Z",
  "lambda": 0.7
}
```

The deployed bundle must include:

- play model
- skip model
- preference model
- ranker
- feature schema
- preprocessing/normalization parameters
- baseline configuration
- hybrid lambda
- model metadata
- version

A model without its preprocessing/schema metadata is not deployable.

---

# 43. Model promotion

Every trained model is evaluated against the currently active model.

Example:

```text
Current NDCG@10 = 0.61
New     NDCG@10 = 0.58
-> reject

Current NDCG@10 = 0.61
New     NDCG@10 = 0.64
and no unacceptable behavioral regression
-> promote
```

Never automatically replace a better model with a worse model.

Promotion must be explicit and recorded in the registry.

Rollback is switching the active bundle back to a prior version.

---

# 44. Evaluation

## Primary offline metric

- NDCG@10

## Secondary ranking metrics

- Recall@10
- Recall@20
- MRR
- HitRate@10

## Behavioral metrics

- play rate
- completion rate
- skip rate
- favorite rate
- replay rate
- recommendation play-through rate

## Product metric

Track:

- session length

but do not optimize it blindly. More listening is not automatically better if recommendation quality declines.

## Required evaluation regimes

1. established user
2. new user
3. very-low-history user
4. server cold start where applicable

## Offline/online separation

Offline evaluation is the deployment gate for v1.

Online behavior is the ultimate product validation and feeds the next training cycle.

---

# 45. Training pipeline

Training runs asynchronously and never inside the recommendation request path.

```text
Jellyfin
  |
  v
event/projection data
  |
  v
outcome processor
  |
  v
training dataset builder
  |
  v
point-in-time feature generation
  |
  v
training examples
  |
  +--> play model
  +--> skip model
  +--> preference model
  |
  v
out-of-fold auxiliary predictions
  |
  v
LambdaRank
  |
  v
evaluation
  |
  +--> reject
  |
  +--> promote
```

## Schedule

Initial:

- synchronization: every few minutes
- outcome processing: every few minutes
- embedding work: asynchronous
- training check: once per day
- training: at most once per day unless manually invoked

## Retraining threshold

Default:

```text
minimumNewEvents = 500
```

Configurable.

If insufficient new data exists, the scheduled training job exits without creating a new production model.

---

# 46. Training dataset record

Canonical conceptual record:

```json
{
  "exampleId": "...",
  "timestamp": "2026-08-13T19:31:12Z",
  "requestId": "...",
  "impressionId": "...",
  "userId": "...",
  "trackId": "...",
  "sessionId": "...",
  "context": {
    "type": "TRACK_RADIO",
    "seedTrackId": "..."
  },
  "features": {},
  "outcome": {
    "played": 1,
    "completionRatio": 0.91,
    "skipped": 0,
    "favorited": 1,
    "replayedSameSession": 0,
    "replayedLater": 0
  },
  "utilityLabel": 0.90
}
```

The dataset builder must retain request grouping.

---

# 47. Training CLI

Expose:

```bash
jellyfy sync
jellyfy embeddings
jellyfy outcomes
jellyfy dataset build
jellyfy train
jellyfy evaluate
jellyfy model promote
```

`jellyfy train` performs:

```text
sync
 -> outcomes
 -> dataset
 -> train
 -> evaluate
 -> optionally promote
```

The CLI must support non-destructive dry-run/evaluation modes.

---

# 48. Background jobs

Initial jobs:

### Sync job
Every few minutes.

### Embedding job
Asynchronously processes new/changed tracks.

### Outcome job
Every few minutes.

### Training check
Once per day.

### Training job
Once per day when threshold is met.

No Celery/Kafka/distributed scheduler is required.

---

# 49. Collaborative filtering details

## Track-track

Build from user listening/co-consumption behavior.

Use weighted interactions rather than treating every event equally.

A basic interaction weight should favor:

- completion
- favorite
- replay

and downweight:

- early skip
- very short play

## Artist-artist

Build from:

- favorites
- meaningful listening
- user affinity

Use smoothed association strength.

## User-user

Build similarity from user preference vectors.

Use this for candidate discovery and `userCFSimilarity`; do not expose other users' identities.

---

# 50. Familiarity vs preference

The implementation must never conflate:

```text
heard many times
```

with:

```text
likes
```

Familiarity features:

- play count
- recent play count
- exposure
- days since last play

Preference features:

- completion
- skip behavior
- favorite
- replay
- artist affinity

This is essential for rediscovery and repeated favorites.

---

# 51. Duplicate/version handling

Duplicate/remaster/version detection is separate from audio similarity.

The implementation should maintain a track/version grouping mechanism sufficient to prevent recommending the exact same recording/version multiple times in a list when policy requires it.

Candidate generation may return such tracks; final policy determines whether duplicates are suppressed.

Audio similarity must not be used as a proxy for exact identity.

---

# 52. Security

The mobile client communicates only with the Jellyfy SR API for recommendation intelligence.

The client authenticates to SR with its Jellyfin MediaBrowser access token. SR validates that token against Jellyfin and binds the request to the local user (§10.5).

Jellyfy SR communicates with Jellyfin using server-side credentials for library sync and token validation.

Never expose:

- Jellyfin server credentials
- Jellyfy SR database credentials
- model artifacts
- local filesystem paths
- raw embeddings
- arbitrary SQL/debug functionality

Debug and administrative operations require server-side authorization.

---

# 53. Configuration

At minimum provide configuration for:

```yaml
server:
  host: "0.0.0.0"
  port: 8000

database:
  url: "postgresql+psycopg://..."

jellyfin:
  base_url: "http://jellyfin:8096"
  api_token: "..."

media:
  paths:
    - "/media/music"

recommendation:
  default_limit: 20
  candidate_target: 800
  hybrid_lambda: 0.70
  exploration_rate:
    HOME: 0.10
    NEXT: 0.10
    TRACK_RADIO: 0.10
    ARTIST_RADIO: 0.10
    ALBUM_RADIO: 0.10
    DISCOVER: 0.20

training:
  schedule: "daily"
  minimum_new_events: 500
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15

session:
  inactivity_minutes: 30
```

Secrets must be supplied through environment variables or an equivalent secret mechanism rather than committed configuration.

---

# 54. Error and degradation behavior

The recommendation service must remain functional when individual subsystems fail.

## Audio unavailable

Fallback:

```text
metadata + artist + CF + taste + session + personal
```

## CF unavailable

Fallback:

```text
artist + metadata + audio + taste + session + personal + exploration
```

## Session unavailable

Use long-term taste and surface context.

## ML model unavailable

Use deterministic baseline.

## Database temporarily unavailable

Return an explicit service error; do not fabricate recommendations.

## No user history

Use cold-start policy.

## No candidates from a generator

Treat the generator as unavailable; do not inject zero-valued fake candidates.

---

# 55. Phase plan

## Phase 1 — Service skeleton

Implement:

- FastAPI
- PostgreSQL
- pgvector
- Docker Compose
- configuration
- health endpoint
- Alembic migrations
- canonical entities

Acceptance:

- service starts;
- DB migrations run;
- health endpoint succeeds;
- server/user/library entities can be stored.

## Phase 2 — Jellyfin integration

Implement:

- Jellyfin client
- full sync
- incremental sync
- tracks
- artists
- albums
- users
- favorites
- playback history
- sync cursors
- media path resolution

Acceptance:

- local projection can be rebuilt;
- incremental sync resumes after interruption;
- IDs remain canonical internally;
- Jellyfin deletions tombstone library rows and do not erase listening events or impressions.

## Phase 3 — Event system

Implement:

- recommendation requests
- impressions
- mobile events
- Jellyfin events
- idempotent event ingestion
- sessionization
- user state projections
- outcome processor

Acceptance:

- a recommendation can be linked to subsequent behavior;
- duplicate mobile events are harmless;
- raw events remain immutable;
- outcomes can be recomputed.

## Phase 4 — Candidate engine

Implement all eight generators:

- personal
- collaborative
- artist
- metadata
- audio
- taste
- session
- exploration

Implement:

- candidate merging
- deduplication
- provenance
- normalization
- filtering

Acceptance:

- each generator can run independently;
- all candidates share the same internal contract;
- source provenance survives deduplication.

## Phase 5 — Baseline Jellyfy SR

Implement:

- feature builder
- deterministic baseline
- diversity policy
- exploration policy
- explanation generation
- recommendation APIs
- impression persistence

Acceptance:

- useful recommendations exist without ML;
- scores are deterministic for identical state;
- debug endpoint explains ranking evidence;
- mobile response contains only safe fields.

## Phase 6 — ML

Implement:

- play model
- skip model
- preference model
- point-in-time dataset generation
- out-of-fold auxiliary predictions
- LambdaRank
- time-based evaluation
- model registry
- promotion/rejection
- rollback

Acceptance:

- no temporal leakage;
- no train/serve feature mismatch;
- model bundles are reproducible;
- worse models are rejected;
- inference automatically falls back to baseline if active ML artifacts are unavailable.

---

# 56. Testing requirements

## Unit tests

At minimum:

- ID mapping
- event idempotency on `(source, eventId)`
- library tombstone (no history cascade)
- sessionization
- completion calculation
- skip classification
- outcome maturation
- feature calculations
- availability flags
- candidate deduplication
- rank-percentile normalization
- baseline scoring
- diversity policy
- exploration policy
- explanation generation

## Integration tests

- Jellyfin sync -> local projection
- event ingestion -> state projection
- recommendation -> impression -> outcome
- candidate generation -> ranking -> response
- model bundle load -> inference
- training dataset -> model training -> registry

## Temporal leakage tests

Construct fixtures where behavior occurs after a recommendation and verify that `as_of` features cannot see it.

## Reproducibility tests

Given the same:

- data snapshot
- feature schema version
- candidate schema version
- model configuration
- random seeds

the training pipeline must produce equivalent artifacts/metrics within the expected ML numerical tolerance.

---

# 57. Definition of done for v1

The implementation is complete when all of the following are true:

- [ ] Jellyfy SR runs as an independent local service beside Jellyfin.
- [ ] PostgreSQL and pgvector are operational.
- [ ] Jellyfin library synchronization is full + incremental + resumable.
- [ ] Canonical internal IDs are used; public IDs are Jellyfin IDs.
- [ ] Raw listening events are immutable.
- [ ] Mobile event ingestion is idempotent on `(source, eventId)`.
- [ ] Jellyfin deletions tombstone library rows; history FKs restrict hard deletes.
- [ ] Recommendation requests and impressions are persisted.
- [ ] Recommendation outcomes are derived from raw events.
- [ ] Outcome maturation is implemented.
- [ ] All eight candidate generators exist.
- [ ] Candidate provenance survives deduplication.
- [ ] Candidate scores have rank/percentile normalization.
- [ ] Candidate filtering is separated from diversity policy.
- [ ] FeatureBuilder is shared by inference and training.
- [ ] Feature availability masks exist.
- [ ] Point-in-time features are implemented.
- [ ] Cold-start degradation works.
- [ ] Deterministic baseline works without ML.
- [ ] Diversity policy works after relevance ranking.
- [ ] Exploration policy works after relevance ranking.
- [ ] Explanations are deterministic.
- [ ] Play/skip/preference models train asynchronously.
- [ ] LambdaRank trains on request-level groups.
- [ ] Auxiliary predictions are out-of-fold for ranker training.
- [ ] Train/validation/test split is chronological.
- [ ] NDCG@10 and secondary metrics are calculated.
- [ ] Model registry stores versions and metrics.
- [ ] Promotion requires evaluation.
- [ ] Rollback is supported.
- [ ] Model artifacts include preprocessing and schema metadata.
- [ ] API never exposes model internals or media paths.
- [ ] Debug endpoint is protected.
- [ ] Training never blocks recommendation inference.

---

# 58. Explicitly resolved contradictions from the source specifications

This section is normative and exists so an implementation agent does not need to infer which earlier statement wins.

## 58.1 API paths/methods

Earlier drafts used both:

- `GET /api/v1/recommendations/next`
- `POST /api/v1/recommendations/next`

**Resolution:** `POST /api/v1/recommendations/next` is canonical because the request may contain session/current-track context and is not purely cacheable resource retrieval.

The other radio, similar, HOME, SEARCH, and DISCOVER paths remain GET as specified above. Optional session and current-track context on those GET routes is passed as query parameters.

## 58.2 Recommendation outcome storage

Earlier drafts described both `RecommendationFeedback` and `recommendation_outcomes`.

**Resolution:** `behavior.recommendation_outcomes` is the canonical persisted derived outcome table. A feedback domain abstraction may exist in code but must not create a competing mutable source of truth.

## 58.3 Event table naming

Earlier implementation drafts called it `play_events`; the DB design called it `listening_events`.

**Resolution:** `behavior.listening_events` is canonical.

## 58.4 Model progression

Earlier documents described v0.1/v0.2/v0.3/v0.4/v0.5/v1.0, while later documents called the complete architecture "v1".

**Resolution:** those labels are **rollout / capability stages**, not the stored or API `modelVersion`.

- v0.1 = deterministic baseline
- v0.2 = behavioral auxiliary models
- v0.3 = collaborative embeddings
- v0.4 = audio/content embeddings
- v0.5 = session features and session generator (not a fourth trained auxiliary)
- v1.0 = complete hybrid + LambdaRank production architecture

The implementation may introduce the subsystems earlier when they are needed by the baseline.

Stored and API `modelVersion` is the bundle id from `models/versions/<id>/` and `manifest.json` (for example `2026-08-13-001`). While only the deterministic baseline is active, use `baseline-v0.1`. Semver placeholders such as `1.0.0` are not a model identity.

## 58.5 Number of auxiliary models

Earlier drafts listed:

- P(play)
- P(skip)
- P(complete)
- P(favorite)
- P(replay)

Later architecture consolidated these into three models.

**Resolution:** v1 trains exactly three auxiliary models:

- play
- skip
- strong preference

Completion, favorite, and replay remain explicit labels/features and feed the strong-preference target.

## 58.6 Baseline score signs

Earlier baseline text accidentally used subtraction for positive features.

**Resolution:** relevance features are added; only explicit penalties are subtracted.

## 58.7 Utility formula

Earlier mathematical text had ambiguous/inverted signs for completion/favorite.

**Resolution:** training `utilityLabel` rewards positive behavior and penalizes rejection. That label is the LambdaRank training target only.

The production ranking score is:

```text
hybridScore = λ * learnedRankScore + (1 − λ) * baselineScore
```

as specified in §24. Diversity/exploration penalties in §36 are applied after that blend. The public API `score` is a calibrated form of the post-policy relevance used in the response, not `utilityLabel` and not P(play).

## 58.8 Candidate quotas vs model weights

**Resolution:** generator quotas control candidate recall only. They do not represent final importance.

## 58.9 Diversity

**Resolution:** diversity is a post-ranking policy layer, never a hidden candidate-generation restriction and not part of the learned relevance target in v1.

## 58.10 Feature snapshots

Earlier text suggested a feature snapshot table but also recommended dynamic point-in-time computation.

**Resolution:** dynamic point-in-time reconstruction is canonical. Persisted snapshots are optional optimization, not required for correctness.

## 58.11 Search recommendation API

**Resolution:** search recommendations are a separate surface and endpoint. They must not be conflated with general recommendations.

## 58.12 Score semantics

**Resolution:** API `score` means calibrated recommendation relevance, not P(play).

## 58.13 Exposure

**Resolution:** returned/generated, displayed, visibly available, and played are distinct exposure levels. Do not treat every returned item as equally observed.

`shown_at` is the impression persistence time. It does not mean the item was displayed.

## 58.14 Outcome status

Earlier diagrams started the lifecycle at `NEW`, while the table defaulted to `OBSERVING` and listed only three statuses.

**Resolution:** persist only `OBSERVING`, `MATURE`, and `TRAINING_READY`. Create outcome rows already `OBSERVING`. `NEW` is not stored.

## 58.15 Model version identity

Earlier API examples used `modelVersion: "1.0.0"` while artifacts used dated bundle ids, and §58.4 used `v0.1`–`v1.0`.

**Resolution:** capability tags and semver examples are not the stored identity. `modelVersion` is the bundle id. `feature_schema_version` and `candidate_schema_version` are required columns on `recommendation_requests`.

## 58.16 Public IDs and event idempotency

Earlier examples used `req_123` / `track-123` and did not name the event uniqueness key.

**Resolution:** public library IDs are Jellyfin IDs. `requestId` is `recommendation_requests.id` (UUID). Persist `(source, eventId)` as `listening_events (source, source_event_id)` and treat that pair as the idempotency key.

## 58.17 Library deletion retention

Earlier foreign keys used `ON DELETE CASCADE` from tracks into listening events and impressions, which would destroy training history if a deleted Jellyfin item were hard-deleted locally.

**Resolution:** tombstone library rows (`available`, `retired_at`). `listening_events.track_id` / `user_id` and `recommendation_impressions.track_id` use `ON DELETE RESTRICT`.

## 58.18 GET versus POST for contextual surfaces

§10.2’s `RecommendationContext` includes `session_id` and `current_track_id` for every surface, while only NEXT was specified as POST.

**Resolution:** HOME, SEARCH, DISCOVER, radio, and similar stay GET and pass optional context as query parameters. Only NEXT is POST.

## 58.19 Exploration generator score

C8’s `predicted_relevance` looked like final ranking inside a generator, which §11.1 forbids.

**Resolution:** C8 uses a generator-local `retrieval_quality * uncertainty * novelty` heuristic. It must not invoke FeatureBuilder or the production models.

## 58.20 Event ingest protocol

The source envelope omitted HTTP status, batching, skip timing fields, and SR authentication.

**Resolution:** one JSON object per `POST /api/v1/events`; `200` persist-and-ack with `{ accepted, duplicate, eventId }`; top-level `positionMs` / `durationMs` required on `SKIP`; authenticate with a Jellyfin MediaBrowser token validated server-side (§10.5).

## 58.21 HOME payload shape

The current jellyfy-player home screen assembles Jellyfin library, latest, and similar rails. The SR public body is a list of tracks.

**Resolution:** v1 `GET /api/v1/recommendations` returns tracks only (`trackId`, `score`, `reason`). Artist/album/playlist cards are not SR response types. The client hydrates tracks from Jellyfin.

---

# 59. Non-goals for the initial implementation

Do not add unless a concrete implementation problem requires them:

- distributed streaming infrastructure
- external vector database
- giant end-to-end neural recommender
- LLM-generated recommendation explanations
- sophisticated counterfactual learning
- learned diversity model
- multi-server global behavioral model
- arbitrary feature materialization
- high-frequency playback telemetry
- online model training per event

The architecture is intentionally sufficient without these components.

---

# 60. Final end-to-end contract

The complete Jellyfy SR learning loop is:

```text
                         JELLYFIN
                            |
                     library/history
                            |
                            v
                    Local projection
                            |
                            +-------------------+
                            |                   |
                            v                   v
                    Candidate generators   Raw behavior
                            |                   |
                            v                   v
                     Candidate merge       Event store
                            |                   |
                            v                   v
                     Feature Builder       Outcome processor
                            |                   |
                            v                   v
                    Auxiliary models       Mature outcomes
                            |                   |
                            +--------+----------+
                                     |
                                     v
                              LambdaRank training
                                     |
                                     v
                              Model evaluation
                                     |
                              +------+------+
                              |             |
                           reject        promote
                                            |
                                            v
                                     Active model bundle
                                            |
                                            v
                                      Recommendation
                                            |
                                            v
                                      Mobile client
                                            |
                                            v
                                        Behavior
                                            |
                                            +----> event store
```

The implementation must preserve these boundaries:

1. Jellyfin is the library source of truth.
2. Raw events are immutable.
3. Outcomes are derived and recomputable.
4. Candidate generation is separate from ranking.
5. Feature construction is shared by training and inference.
6. Historical features are point-in-time.
7. Auxiliary models are separate from the final ranker.
8. The deterministic baseline is retained as a safety floor.
9. Diversity/exploration are post-ranking policies.
10. Every recommendation is traceable to a request, model version, candidate provenance, features, and subsequent outcome.

This is the complete implementation contract for Jellyfy SR v1.

---

# 61. Current jellyfy-player (integration notes)

As of this specification, jellyfy-player talks only to Jellyfin. It has no `/api/v1` client and does not POST `/api/v1/events`.

That does not change the SR contract. Implement the service against this document. Player work is a later integration:

| Player behavior today | SR contract to implement |
|---|---|
| Home assembles Jellyfin `Items`, `Items/Latest`, and `Items/{id}/Similar` | `GET /api/v1/recommendations` returns tracks only; client hydrates via Jellyfin |
| Radio / InstantMix uses `GET /Items/{id}/InstantMix` | Map seed type to `/radio/tracks\|artists\|albums/{id}` |
| Search is Jellyfin `GET /Items?searchTerm=` | `GET /api/v1/recommendations/search?query=` is a separate personalization surface |
| Similar artists use Jellyfin Similar endpoints | `GET /api/v1/artists/{artistId}/similar` |
| Playback and favorites report only to Jellyfin Sessions / UserFavoriteItems | Client must later emit the §9 envelope; SR must also ingest Jellyfin-sourced transitions in Phase 3 |
| Auth is Jellyfin `AuthenticateByName` + MediaBrowser token | SR validates that same token (§10.5) |

Jellyfin `Sessions/Playing/Stopped` does not distinguish skip from completion. SR must not infer `SKIP` versus `PLAY_COMPLETE` from a Jellyfin `Stopped` event alone. Prefer explicit mobile `SKIP` / `PLAY_COMPLETE`. When only Jellyfin progress exists, derive a provisional outcome from position and duration, and keep the raw event type honest to the source.
