# Jellyfy SR

Recommendation service that sits beside one Jellyfin server.

Jellyfin stays authoritative for library metadata, users, favorites, and playback. This service keeps a recommendation projection, records listening events, ranks with eight candidate generators plus a hybrid LightGBM ranker, and trains new bundles offline. The contract is [`Jellyfy-SR-consolidated-spec.md`](Jellyfy-SR-consolidated-spec.md).

Published image: `faldji/jellyfy-sr:0.1.0`.

## Run

```bash
cp .env.example .env
docker compose up --build
```

- API: `http://127.0.0.1:8000/health`
- Admin: `http://127.0.0.1:8000/admin` (set `JELLYFY_ADMIN__TOKEN`)
- Postgres: `127.0.0.1:5432`

The image installs the package, runs `alembic upgrade head`, then serves with uvicorn. Compose does not mount the source tree. Model files and the music library are volumes (`./models`, `JELLYFY_MEDIA_PATH`).

Rebuild the local projection when you want a fresh sync or a new model:

```bash
docker compose exec api jellyfy sync --full
docker compose exec api jellyfy outcomes
docker compose exec api jellyfy embeddings
docker compose exec api jellyfy train
```

`jellyfy train` records a bundle. Promotion keeps the active model unless the new bundle's test NDCG@10 is higher and the test split has at least 20 items with utility ≥ 0.60. Jellyfin resume positions are not listening events. A recommendation is labeled from events that name its request id, or from the same track inside that session.

## Publish

```bash
docker compose build
docker compose push
```

That tags and pushes `faldji/jellyfy-sr:0.1.0`. The image has no `.env`, database dump, or trained bundles.

## Configuration

Defaults live in `config/default.yaml`. Secrets come from the environment (see `.env.example`):

- `JELLYFY_DATABASE__URL`
- `JELLYFY_JELLYFIN__BASE_URL`
- `JELLYFY_JELLYFIN__API_TOKEN`
- `JELLYFY_ADMIN__TOKEN`
- `JELLYFY_MEDIA_PATH` (host path mounted at `/media/music`)

## Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Integration tests commit. Point them at an empty database, not a library you care about:

```bash
JELLYFY_DATABASE__URL=postgresql+psycopg://jellyfy:jellyfy@127.0.0.1:5432/jellyfy_sr_test pytest -m integration
```
