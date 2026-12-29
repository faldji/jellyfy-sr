FROM cgr.dev/chainguard/python:latest-dev AS builder

USER root
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY docker/collect-runtime-libs.py /tmp/collect-runtime-libs.py
RUN apk update \
    && apk upgrade --no-cache \
    && apk add --no-cache libgomp libsndfile ffmpeg-9.1 \
    && python /tmp/collect-runtime-libs.py \
    && python -m venv /opt/venv \
    && rm -rf /opt/venv/lib/python*/ensurepip

ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY config ./config.default
COPY alembic.ini ./
COPY docker/entrypoint.py ./docker/entrypoint.py

# wheel 0.46.2, jaraco.context 6.1.0, and setuptools 84.1.0 clear the
# Scout findings that pip's bundled copies still ship.
RUN pip install --no-cache-dir --upgrade pip 'setuptools>=84.1.0' 'wheel>=0.46.2' \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install --no-cache-dir '.[pretrained-audio]' \
    && pip install --no-cache-dir --upgrade 'wheel>=0.46.2' 'jaraco.context>=6.1.0' 'setuptools>=84.1.0' \
    && python -c "import importlib.metadata as m; \
assert tuple(int(p) for p in m.version('setuptools').split('.')[:3]) >= (84, 1, 0); \
assert tuple(int(p) for p in m.version('wheel').split('.')[:3]) >= (0, 46, 2); \
assert tuple(int(p) for p in m.version('jaraco.context').split('.')[:3]) >= (6, 1, 0); \
print(m.version('setuptools'), m.version('wheel'), m.version('jaraco.context'))" \
    && rm -rf /opt/venv/lib/python*/site-packages/pip \
        /opt/venv/lib/python*/site-packages/pip-*.dist-info \
        /opt/venv/bin/pip /opt/venv/bin/pip3 /opt/venv/bin/pip3.* \
    && find /opt/venv -name '*.whl' -delete \
    && mkdir -p /app/models/versions /app/models/metadata

FROM cgr.dev/chainguard/python:latest

USER root
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    JELLYFY_CONFIG=/app/config/default.yaml \
    HF_HOME=/app/models/huggingface

COPY --from=builder /out/ /
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app

RUN ["/usr/bin/ffmpeg", "-hide_banner", "-version"]
RUN ["/opt/venv/bin/python", "-c", "import jellyfy_sr, lightgbm, sklearn, soundfile, psycopg, torch, transformers"]

EXPOSE 8000

ENTRYPOINT ["/opt/venv/bin/python", "/app/docker/entrypoint.py"]
