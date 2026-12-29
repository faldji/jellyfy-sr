"""Tag enrichment job entrypoint, shared by the CLI and the scheduler."""

from __future__ import annotations

import logging

from sqlalchemy import text

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.jellyfin.enrichment import enrich

log = logging.getLogger(__name__)

# Arbitrary, but unique among this database's advisory locks.
_LOCK_KEY = 7_316_001


def run_enrichment(
    *,
    contact: str | None = None,
    limit: int | None = None,
    refresh: bool = False,
    settings: Settings | None = None,
) -> dict[str, int] | None:
    """Returns None when there is no contact or another run is already in progress."""
    settings = settings or get_settings()
    contact = (contact or settings.enrichment.contact).strip()
    if not contact:
        log.info("Skipping enrichment: JELLYFY_ENRICHMENT__CONTACT is not set")
        return None
    with session_scope() as session:
        # Overlapping runs would exceed the providers' rate limits.
        with session.get_bind().connect().execution_options(isolation_level="AUTOCOMMIT") as lock:
            if not lock.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": _LOCK_KEY}):
                log.info("Skipping enrichment: another run is in progress")
                return None
            try:
                report = enrich(
                    session,
                    contact=contact,
                    limit=limit,
                    refresh=refresh,
                    retry_empty_days=settings.enrichment.retry_empty_days,
                )
            finally:
                lock.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": _LOCK_KEY})
    log.info("Enrichment finished: %s", report)
    return report
