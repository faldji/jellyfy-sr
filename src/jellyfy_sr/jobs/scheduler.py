"""Background jobs: Jellyfin sync, outcome recompute, daily training check."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler

from jellyfy_sr.config import get_settings
from jellyfy_sr.jobs.candidate_pool import run_candidate_pool_cleanup
from jellyfy_sr.jobs.embeddings import run_embeddings
from jellyfy_sr.jobs.enrichment import run_enrichment
from jellyfy_sr.jobs.outcomes import run_outcomes
from jellyfy_sr.jobs.sync import run_sync
from jellyfy_sr.jobs.training import run_training_check

log = logging.getLogger(__name__)


def start_scheduler() -> BackgroundScheduler:
    settings = get_settings()
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        run_outcomes,
        "interval",
        minutes=max(1, settings.outcomes.interval_minutes),
        id="outcome-recompute",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        run_candidate_pool_cleanup,
        "interval",
        days=1,
        id="candidate-pool-retention",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    if settings.jellyfin.api_token.strip():
        scheduler.add_job(
            run_sync,
            "interval",
            minutes=max(1, settings.sync.interval_minutes),
            id="jellyfin-sync",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        log.info("Scheduled Jellyfin sync every %s minutes", settings.sync.interval_minutes)
    else:
        log.info("Jellyfin sync job not scheduled: no API token")
    if settings.enrichment.contact.strip():
        # Daily, so new items and failures are picked up; empty results wait retry_empty_days.
        scheduler.add_job(
            run_enrichment,
            "interval",
            days=1,
            # Soon after startup, or frequent restarts would postpone it forever.
            next_run_time=datetime.now(UTC) + timedelta(minutes=10),
            id="enrichment",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        log.info("Scheduled daily tag enrichment")
    scheduler.add_job(
        run_embeddings,
        "interval",
        minutes=settings.embeddings.interval_minutes,
        id="embeddings",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    log.info("Scheduled embedding job every %s minutes", settings.embeddings.interval_minutes)
    if settings.training.schedule == "daily":
        scheduler.add_job(
            run_training_check,
            "cron",
            hour=3,
            minute=15,
            id="training-check",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        log.info("Scheduled daily training check at 03:15")
    scheduler.start()
    log.info("Scheduled outcome recompute every %s minutes", settings.outcomes.interval_minutes)
    return scheduler
