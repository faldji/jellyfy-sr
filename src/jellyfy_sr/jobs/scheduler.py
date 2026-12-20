"""Background jobs: Jellyfin sync, outcome recompute, daily training check."""

from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler

from jellyfy_sr.config import get_settings
from jellyfy_sr.jobs.embeddings import run_embeddings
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
    scheduler.add_job(
        run_embeddings,
        "interval",
        minutes=max(1, settings.embeddings.interval_minutes),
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
