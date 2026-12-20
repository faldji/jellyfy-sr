"""Asynchronous embedding job for new and changed tracks."""

from __future__ import annotations

import logging

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.session import session_scope
from collections.abc import Callable
from typing import Any

from jellyfy_sr.embeddings.pipeline import EmbeddingReport, JobCancelled, build_embeddings

log = logging.getLogger(__name__)


def run_embeddings(
    *,
    full: bool = False,
    audio: bool = True,
    limit: int | None = None,
    settings: Settings | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> EmbeddingReport:
    settings = settings or get_settings()
    audio_limit = limit
    if audio_limit is None and not full:
        audio_limit = settings.embeddings.audio_batch_size
    with session_scope() as session:
        report = build_embeddings(
            session,
            settings,
            full=full,
            audio=audio,
            audio_limit=audio_limit,
            on_progress=on_progress,
            should_stop=should_stop,
        )
    log.info(
        "Embeddings: metadata=%s audio=%s/%s skipped cf_tracks=%s taste_users=%s",
        report.metadata_upserted,
        report.audio_upserted,
        report.audio_unavailable,
        report.collaborative_tracks,
        report.users_taste,
    )
    return report
