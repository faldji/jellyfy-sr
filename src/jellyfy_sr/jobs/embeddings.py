"""Asynchronous embedding job for new and changed tracks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.embeddings.pipeline import EmbeddingReport, build_embeddings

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
    with session_scope() as session:
        report = build_embeddings(
            session,
            settings,
            full=full,
            audio=audio,
            audio_limit=limit,
            on_progress=on_progress,
            should_stop=should_stop,
        )
    log.info(
        "Embeddings: metadata=%s audio=%s failed=%s unavailable=%s taste_users=%s",
        report.metadata_upserted,
        report.audio_upserted,
        report.audio_failed,
        report.audio_unavailable,
        report.users_taste,
    )
    return report
