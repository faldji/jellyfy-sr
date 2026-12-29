# Architecture

Paths are relative to `src/jellyfy_sr/`.

```
Jellyfin ──sync──▶ Postgres (library, events, vectors) ◀── events / displayed ── player
                        │
        embeddings, enrichment, outcomes, training (jobs/)
                        │
player ◀── track ids ── API ── candidates → features → ranking → policy
```

## API

All under `/api/v1`, authenticated with the player's Jellyfin token (`api/auth.py`).
Responses carry `requestId`, `modelVersion` and ordered `trackId`s (Jellyfin ids).

| Endpoint | Surface |
|---|---|
| `GET /recommendations` | HOME |
| `GET /recommendations/search?query=` | SEARCH |
| `POST /recommendations/next` | NEXT |
| `GET /radio/tracks/{id}`, `/radio/artists/{id}`, `/radio/albums/{id}` | radios |
| `POST /events` | play, skip, complete, favorite… |
| `POST /recommendations/{requestId}/displayed` | positions actually on screen |
| `GET /debug/recommendations/{requestId}` | admin only |

`/health` is unversioned and reports `modelStatus` (`ok`, `baseline`, `degraded`).

## Serving a request (`recommend/service.py`)

1. Resolve seeds and the listening session.
2. Load the catalog snapshot (`candidates/catalog.py`): tracks, artists, genres and external tags,
   user state, session tracks, vectors.
3. Run the generators with per-surface quotas (`candidates/quotas.py`), merge by track, order by
   number of sources then best percentile, keep `candidate_target`.
4. Build features (`features/builder.py`).
5. Score with the baseline; if a bundle is active, blend `hybrid_lambda` learned +
   `1 - hybrid_lambda` baseline. Any model failure falls back to the baseline.
6. Surface boosts, cold start (only while taste is weak), then fatigue: up to `fatigue_penalty`
   off recently shown tracks, 6 h half-life, not for search.
7. Sort, diversity penalties (same artist, album, or another version of the recording), then
   reserve `exploration_rate` slots for novel candidates.
8. Record the request, shown positions, served features and candidate pool.

The admin playground runs the same path with `record=False`, so previews never count as history.

## Candidate generators (`candidates/`)

| Generator | Finds |
|---|---|
| personal | favorites, most and recently played, forgotten favorites |
| artist_similarity | tracks of artists sharing genres, tags and name tokens |
| metadata | query match, or similar genre, tag, title, year, artist, album |
| audio | CLAP neighbours of the seed, session or recent tracks |
| taste | nearest to long-term and recent taste |
| session | continues the current seed, track and session |
| exploration | genre-fitting tracks few have played |

For artist and album radio, up to 8 favorite or most played tracks of the seed stand in for it.

## Vectors (`embeddings/`)

One row per track or user and kind; a rebuild replaces only what changed (source hash).

- **audio**: CLAP (`laion/clap-htsat-fused`, pinned revision), several 10 s windows per file.
- **metadata**: hashed genres, tags, title, artist, album and year.
- **taste**: time-decayed centroid of liked and played tracks, long-term and recent.

## Learning

1. Every shown track gets an outcome row. The player reports which positions were on screen.
2. `jellyfy outcomes` labels rows from events carrying that request id; after 24 h they are
   training-ready.
3. The dataset uses the features logged at serving time. Rows never seen or touched are dropped, as
   are excluded users (`training/dataset.py`).
4. `jellyfy train` splits by time, fits play/skip/preference classifiers and a LambdaRank model, and
   records a bundle with its feature schema version.

The daily check trains once enough new events exist.

## Activation (`models/registry.py`)

Promotion and rollback always validate the bundle's schema and run an inference smoke test. On
failure the current model stays active and the admin API answers 409 with the reason. Unless forced,
the candidate must beat the active model (or the baseline) on NDCG@10 over comparable outcomes without
worsening skip or completion rates beyond the configured limits.

## Player contract

The player keeps SR order, tags hydrated items with `requestId` and position, sends that reference
with events for plays started from a recommendation, and reports displayed positions. It falls back
to Jellyfin when SR is off or unreachable.
