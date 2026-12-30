# Jellyfy SR

Personal music recommendations for one Jellyfin server.

Jellyfin stays authoritative for the library, users, favorites and playback. This service keeps a
projection of the library, records listening, ranks tracks with seven candidate generators and an
optional LightGBM ranker, and learns from what was actually shown and played.

How it works: [ARCHITECTURE.md](ARCHITECTURE.md).

## Run

```bash
cp .env.example .env   # fill in the Jellyfin URL, API token and admin token
docker compose up --build
```

- API and health: `http://127.0.0.1:8000/health`
- Admin dashboard and playground: `http://127.0.0.1:8000/admin`

The container applies database migrations before serving. `./models` (bundles and model cache) and
the music folder (`JELLYFY_MEDIA_PATH`, read only) are mounted as volumes.

## First setup

```bash
docker compose exec api jellyfy sync --full
docker compose exec api jellyfy enrich --contact you@example.com   # optional, about 35 min per 650 items
docker compose exec api jellyfy embeddings                         # CLAP; about 2 s per track on CPU
```

Jellyfin sync, embeddings and outcome labelling then run on a schedule.

| Command | Purpose |
|---|---|
| `jellyfy sync [--full]` | Mirror the Jellyfin library, users and favorites |
| `jellyfy enrich [--refresh] [--limit N]` | Genre and mood tags from MusicBrainz and TheAudioDB |
| `jellyfy embeddings [--full] [--no-audio] [--limit N]` | Audio, metadata and taste vectors |
| `jellyfy outcomes [--full]` | Label shown recommendations from listening events. Only those that can still change; `--full` redoes all, after changing the rules or `outcomes`/`session` settings |
| `jellyfy dataset build` | Export the training examples as JSONL |
| `jellyfy train [--promote] [--dry-run] [--sync]` | Train and evaluate a new bundle |
| `jellyfy evaluate [--version V]` | Score a saved bundle |
| `jellyfy model promote V [--force]` / `model rollback` | Change the active bundle |

`enrich` sends MusicBrainz ids only. MusicBrainz requires a contact (email or URL) with every
request; set `JELLYFY_ENRICHMENT__CONTACT` to run it daily. New items and failed lookups are
retried each run, empty results every 90 days, stored tags never.

## Configuration

Defaults are in `config/default.yaml`; environment variables override them
(`JELLYFY_<SECTION>__<KEY>`). See `.env.example`.

- Ranking weights can be tried and saved in the admin playground. Saved weights override the config.
- Put test accounts' Jellyfin user ids in `JELLYFY_TRAINING__EXCLUDED_USERS` so their listening is
  never trained on.
- Changing `embeddings.audio_model` or its pinned `audio_revision` re-embeds the whole library.

## Backup

```bash
docker compose exec -T db pg_dump -U jellyfy -Fc jellyfy_sr > database.dump
tar -czf files.tar.gz models config .env docker-compose.yml
```

Both contain private data. Listening history exists only in the database.

## Tests

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
# Use a disposable database with pgvector: tests commit.
export JELLYFY_DATABASE__URL=postgresql+psycopg://jellyfy:jellyfy@127.0.0.1:5432/jellyfy_sr_test
alembic upgrade head && pytest
```

Integration tests are skipped when `JELLYFY_DATABASE__URL` is unset.
