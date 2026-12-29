"""Daily training-check job. Never auto-promotes."""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from jellyfy_sr.config import Settings, get_settings
from jellyfy_sr.db.models import ListeningEvent, TrainingRun
from jellyfy_sr.db.session import session_scope
from jellyfy_sr.training.train import TrainReport, run_train

log = logging.getLogger(__name__)


def count_new_events(session: Session) -> int:
    last = session.scalar(select(func.max(TrainingRun.completed_at)).where(TrainingRun.status == "COMPLETED"))
    stmt = select(func.count()).select_from(ListeningEvent)
    if last is not None:
        stmt = stmt.where(ListeningEvent.occurred_at > last)
    return int(session.scalar(stmt) or 0)


def run_training_check(settings: Settings | None = None) -> TrainReport:
    settings = settings or get_settings()
    with session_scope() as session:
        new_events = count_new_events(session)
    minimum = settings.training.minimum_new_events
    if new_events < minimum:
        log.info("Training check skipped: %s new events < %s", new_events, minimum)
        return TrainReport(
            status="skipped",
            message=f"{new_events} new events < minimum {minimum}",
            training_examples=0,
        )
    log.info("Training check starting: %s new events", new_events)
    return run_train(settings, promote=False, dry_run=False, sync=False)
