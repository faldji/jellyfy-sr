"""Jellyfin sync job entrypoint."""

from __future__ import annotations

import logging

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.jellyfin.client import HttpJellyfinClient
from jellyfy_sr.jellyfin.language import annotate_library
from jellyfy_sr.jellyfin.sync import SyncReport, SyncService

log = logging.getLogger(__name__)


def run_sync(*, full: bool = False, settings: Settings | None = None) -> SyncReport | None:
    settings = settings or get_settings()
    if not settings.jellyfin.api_token.strip():
        log.info("Skipping Jellyfin sync: JELLYFY_JELLYFIN__API_TOKEN is not set")
        return None
    try:
        with HttpJellyfinClient(settings.jellyfin.base_url, settings.jellyfin.api_token) as client:
            with session_scope() as session:
                report = SyncService(session, client, settings).run(full=full)
    except Exception:
        log.exception("Jellyfin sync failed talking to %s", settings.jellyfin.base_url)
        raise
    log.info("Jellyfin sync finished: %s", report)
    try:
        with HttpJellyfinClient(settings.jellyfin.base_url, settings.jellyfin.api_token) as client:
            with session_scope() as session:
                log.info("Language annotation: %s", annotate_library(session, client))
    except Exception:
        # The library sync stands on its own; this is retried on the next run.
        log.exception("Language annotation failed")
    return report
