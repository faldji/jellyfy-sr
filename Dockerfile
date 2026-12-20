FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JELLYFY_CONFIG=/app/config/default.yaml

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY alembic.ini ./

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir . \
    && mkdir -p /app/models/versions /app/models/active /app/models/metadata

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn jellyfy_sr.main:app --host 0.0.0.0 --port 8000"]
